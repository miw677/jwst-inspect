# %% [markdown]
# # 1. Complete Surface Thermal States
# Build per-face surface thermal states of the current JWST and Roman releases in which every visible side carries a temperature and a low and high bracket: JWST's occluders, bus and telescope-side exteriors and Roman's every class solved in a steady radiative equilibrium on the GPU with NVIDIA Warp around the fixed CP3 membranes and the sourced set points, every coating, power and draw read from a public document, then image both through the device LWIR view the observatory window runs.
#
# ## Contents
# - [1. Complete Surface Thermal States](#1-complete-surface-thermal-states)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Sources](#3-sources)
# - [4. JWST Model](#4-jwst-model)
# - [5. Roman Model](#5-roman-model)
# - [6. Solves](#6-solves)
# - [7. Gates](#7-gates)
# - [8. States & LWIR Preview](#8-states--lwir-preview)
# - [9. Staging & Summary](#9-staging--summary)
#
# **Goal:** a surface thermal state per current target with no visible area left without a temperature, each side's value a solve over sourced inputs with its bracket beside it.
# **Deliverables:** the sources manifest and facts, the coating rows and cases, the JWST identity and set-point checks, both networks and their sealed surfaces, the ladders, the bracket cases, the gates, both states, LWIR previews, the staged `surface_thermal_states` v3, a compute plot and a summary.
# **Acceptance:** the protocol `research/studies/semantics_zones_anomalies/protocols/surface_thermal_states_v2.md`, registered before this run.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
import hashlib  # digests of inputs and staged files
import io  # the technical-information member read from its tarball
import json  # sidecars, records and the summary
import os  # documented knobs
import platform  # interpreter version for the reproduction record
import shutil  # staging copies
import subprocess  # device query, the curl download path and the custody scan
import sys  # interpreter version
import tarfile  # the Roman technical-information release
import time  # elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # device memory pool between exchanges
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
    coatings,  # Henninger 1984 and Kauder 2005 rows read from the report text
    publication,  # staging and the reproduction record
    telemetry,  # background compute sampler
)
from dtlib import damage_sources as ds  # downloads, cache reuse and fact matching
from dtlib import lwir_view as lv  # the device LWIR view the observatory window runs
from dtlib import perforation as pf  # the CP3 spot inputs
from dtlib import surface_model as sm  # class cases and the per-target model
from dtlib import surface_thermal as st  # scene faces, CP3 set points and the state files
from dtlib import thermal_surface as ts  # the surface radiative solver

wp.init()
print(f"[states imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} warp={wp.__version__} solver={ts.__file__} model={sm.__file__} view={lv.__file__}", flush=True)
print(f"[states imports] warp CUDA devices visible: {wp.get_cuda_device_count()}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every input path, ladder, case and gate knob, with its documented default; the model map points every number at its source.

# %%
# Resolve the parameters and the output tree.
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
MODEL_CONFIG = Path(os.environ.get("DT_STATES_MODEL", "config/thermal/surface_thermal_v2.yaml"))
model_cfg = yaml.safe_load(MODEL_CONFIG.read_text(encoding="utf-8"))
sources_cfg = yaml.safe_load(Path(model_cfg["sources"]).read_text(encoding="utf-8"))
JCFG, RCFG = model_cfg["targets"]["jwst"], model_cfg["targets"]["roman"]
JWST_SCENE = Path(os.environ.get("DT_STATES_JWST_SCENE", JCFG["scene"]))
JWST_PRIOR_SCENE = Path(os.environ.get("DT_STATES_JWST_PRIOR_SCENE", JCFG["prior_scene"]))
CP3_ROOT = Path(os.environ.get("DT_STATES_CP3_RECORD", JCFG["cp3_record"]))
JWST_CONFIG = Path(JCFG["cp3_config"])
ROMAN_CONFIG = Path(RCFG["v1_config"])
roman_cfg = yaml.safe_load(ROMAN_CONFIG.read_text(encoding="utf-8"))
ROMAN_SCENE = Path(os.environ.get("DT_STATES_ROMAN_SCENE", RCFG["scene"]))
STATES_VERSION = os.environ.get("DT_STATES_VERSION", "v3")  # the surface_thermal_states version this run stages
LWIR_SHEET = Path(os.environ.get("DT_STATES_LWIR_SHEET", "/data/shared/assets/digital_twin/inspector_microsat/versions/v3/inspector_spec_v1_2.yaml"))
FLIGHT_STATE_ROMAN = Path(os.environ.get("DT_STATES_FLIGHT_STATE_ROMAN", "/data/shared/assets/digital_twin/flight_stages/versions/v6/flight_state_roman.json"))
FLIGHT_RECORD = Path(os.environ.get("DT_STATES_FLIGHT_RECORD", "/data/groups/digital_twin/records/runs/lighting_epochs/flight_epoch_replay__20261026T201809Z__apmc5__8e3259"))
OBLIQUITY_DEG = float(os.environ.get("DT_STATES_OBLIQUITY_DEG", "23.4392794444"))  # J2000 obliquity, the flight replay's OBLIQUITY_J2000_DEG
CORE_BANDS = int(os.environ.get("DT_STATES_CORE_BANDS", "24"))  # the CP3 run of record's production band count
CP3_PATCH_M = json.loads((CP3_ROOT / "outputs/figures/layer_maps.sidecar.json").read_text(encoding="utf-8"))["patch_m"]
NEAREST_M = float(os.environ.get("DT_STATES_CP3_NEAREST_M", str(CP3_PATCH_M)))  # farthest in-plane distance to the CP3 cell a coated-copy triangle may take, default one CP3 patch edge
CACHE_MANIFEST = Path(os.environ.get(sources_cfg["cache"]["env"], sources_cfg["cache"]["default"].format(user=os.environ["USER"])))  # the default names the invoking account's scratch
KNOBS = ts.surface_knobs(RUN_MODE)
# infrared rays per patch side: four times v1's production count, so the small low-emittance bodies converge on the ray ladder
KNOBS["ir_rays"] = int(float(os.environ.get("DT_SURFACE_IR_RAYS_PER_NODE", "65536" if RUN_MODE == "full" else "256")))
PATCH_LADDER = [float(v) for v in os.environ.get("DT_SURFACE_PATCH_LADDER", "0.25:0.125" if RUN_MODE == "full" else "1.0:0.5").split(":")]
RAY_LADDER = [int(float(v)) for v in os.environ.get("DT_SURFACE_RAY_LADDER", "16384:65536" if RUN_MODE == "full" else "128:256").split(":")]
ENCLOSED_FRAC = float(os.environ.get("DT_SURFACE_ENCLOSED_FRAC", "0.5"))
SEAL_ROUNDS = int(os.environ.get("DT_SURFACE_ENCLOSED_ROUNDS", "4"))
FLOOR_K = {"roman": float(os.environ.get(RCFG["floor"]["env"], str(RCFG["floor"]["default"])))}  # JWST's floor defaults to a CP3 bracket end, read once the CP3 set points are placed
GATE_CLOSURE = float(os.environ.get("DT_GATE_SURFACE_CLOSURE", "1e-9"))
GATE_NODE_BALANCE = float(os.environ.get("DT_GATE_SURFACE_NODE_BALANCE", "0.01"))  # G1-26's preregistered 1 percent of characteristic energy, per unknown
GATE_PATCH_K = float(os.environ.get("DT_GATE_SURFACE_PATCH_K", "5.0"))
GATE_RAY_K = float(os.environ.get("DT_GATE_SURFACE_RAY_K", "2.0"))
GATE_RECIPROCITY_RATIO = float(os.environ.get("DT_GATE_SURFACE_RECIPROCITY_RATIO", "0.65"))
GATE_CP3_LAYER_K = float(os.environ.get("DT_GATE_CP3_LAYER_K", "1e-9"))  # roundoff of the area-weighted layer means, which equal CP3's case ends by construction
GATE_UNCONVERGED_AREA = float(os.environ.get("DT_GATE_SURFACE_UNCONVERGED_AREA", "0.05"))  # v1's largest share of the solved side area whose body side may stay unconverged, here carried in its bracket
PREVIEW_FRAMES = int(os.environ.get("DT_PREVIEW_FRAMES", "60" if RUN_MODE == "full" else "5"))
PREVIEW_RANGE_M = {"jwst": float(os.environ.get("DT_PREVIEW_RANGE_JWST_M", "40")), "roman": float(os.environ.get("DT_PREVIEW_RANGE_ROMAN_M", "20"))}
PREVIEW_MAX_BOUNCES = int(os.environ.get("DT_PREVIEW_MAX_BOUNCES", "64"))  # specular bounces per preview pixel; JWST's gold and VDA faces keep more than half a path's throughput past the view's default 8
POLL_S = float(os.environ.get("DT_STATES_POLL_S", "5"))
CURL_STALL_S = int(os.environ.get("DT_SOURCES_CURL_STALL_S", "120"))  # curl's low-speed window: abort when under one byte per second for this long
SHARED_PREFIX = "/data/shared/"
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
TABLES, FIGURES, STATES, RAW = OUTPUT_ROOT / "tables", OUTPUT_ROOT / "figures", OUTPUT_ROOT / "states", OUTPUT_ROOT / "raw"
for folder in tqdm((TABLES, FIGURES, STATES, RAW), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
print(f"[states params] run_mode={RUN_MODE} seed={SEED} attempt={ATTEMPT['attempt_id']} protocol={ATTEMPT['protocol']} sha={ATTEMPT['protocol_sha256'][:16]} model={MODEL_CONFIG}", flush=True)
print(f"[states params] jwst={JWST_SCENE} prior={JWST_PRIOR_SCENE.name} cp3={CP3_ROOT.parent.name} roman={ROMAN_SCENE} sheet={LWIR_SHEET} cache={CACHE_MANIFEST}", flush=True)
print(f"[states params] knobs={KNOBS} patch ladder {PATCH_LADDER} m, ray ladder {RAY_LADDER}, enclosed share {ENCLOSED_FRAC}, CP3 nearest {NEAREST_M} m, Roman floor {FLOOR_K['roman']} K", flush=True)
print(f"[states params] gates: closure {GATE_CLOSURE}, residual {KNOBS['solve_tol']}, node balance {GATE_NODE_BALANCE}, patch {GATE_PATCH_K} K, rays {GATE_RAY_K} K, reciprocity {GATE_RECIPROCITY_RATIO}; preview {PREVIEW_FRAMES} frames at {PREVIEW_RANGE_M} m", flush=True)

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
sampler.set_phase("sources")
print(f"[states compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ## 3. Sources
# Read every coating row, power and draw from its document: the sealed records' downloads as they are, the new documents downloaded into this attempt.

# %% [markdown]
# ### 3.1 Documents
# A document in a sealed record is read there and checked against that record's manifest; a new document is downloaded, or reused from the cache only when its file still carries the recorded sha256, and the server that refuses Python's client is fetched with curl.

# %%
# Resolve every document and write the sources manifest.


def curl_fetch(url, dest):
    """Download one URL with curl to a partial file, refuse anything that is not a PDF, and return its manifest row."""
    retrieved = ds.utc_now()
    print(f"[sources curl] url={url} retrieved_at_utc={retrieved} dest={dest}", flush=True)
    part = dest.with_suffix(dest.suffix + ".part")
    out = subprocess.run(["curl", "-sS", "-L", "-A", ds.USER_AGENT, "--speed-limit", "1", "--speed-time", str(CURL_STALL_S), "-o", str(part), "-w", "%{http_code} %{content_type}", url], capture_output=True, text=True)
    status, _, ctype = out.stdout.partition(" ")
    if out.returncode != 0 or part.read_bytes()[:5] != b"%PDF-":
        raise RuntimeError(f"curl {url}: exit {out.returncode}, status {status}, {out.stderr.strip()[:200]}")
    part.replace(dest)
    return {"url": url, "path": str(dest), "bytes": dest.stat().st_size, "sha256": ds.sha256_file(dest), "retrieved_at_utc": retrieved, "http_status": int(status), "content_type": ctype, "cache": "miss", "cached_from": None}


records = {rid: Path(root) for rid, root in sources_cfg["records"].items()}
cache = pd.read_csv(CACHE_MANIFEST) if CACHE_MANIFEST.is_file() else None
print(f"[sources] cache manifest {CACHE_MANIFEST}: {'absent, every new document is downloaded' if cache is None else f'{len(cache)} rows'}", flush=True)
DOCS, man_rows = {}, []
for name, d in tqdm(list(sources_cfg["documents"].items()), desc="documents"):
    if "record" in d:
        path = records[d["record"]] / d["file"]
        rec = pd.read_csv(records[d["record"]] / "outputs/tables/source_manifest.csv")
        hit = rec[rec.path.map(lambda p: Path(p).name) == path.name].iloc[-1]
        digest = ds.sha256_file(path)
        if digest != hit.sha256:
            raise RuntimeError(f"{path} sha256 {digest[:12]} is not the {hit.sha256[:12]} its record names")
        row = {"url": hit.url, "path": str(path), "bytes": path.stat().st_size, "sha256": digest, "retrieved_at_utc": hit.retrieved_at_utc, "http_status": int(hit.http_status), "content_type": hit.content_type, "cache": f"sealed record {d['record']}", "cached_from": None}
        print(f"[sources record] {name} from record {d['record']}: {path.name} sha256 {digest[:12]} retrieved {hit.retrieved_at_utc} from {hit.url}", flush=True)
    else:
        dest = RAW / f"{name}.pdf"
        try:
            row = ds.fetch_or_reuse(d["url"], dest, cache)
        except Exception as err:  # noqa: BLE001
            print(f"[sources] Python's client could not fetch {name} ({err!r}); trying curl", flush=True)
            row = curl_fetch(d["url"], dest)
        path = dest
    DOCS[name] = {"path": Path(row["path"]), "kind": d["kind"], "title": d["title"]}
    man_rows.append({"document": name, "title": d["title"], **row})
sources_manifest = pd.DataFrame(man_rows)
sources_manifest.to_csv(TABLES / "sources_manifest.csv", index=False)
print(f"[sources] {len(sources_manifest)} documents, {int(sources_manifest.bytes.sum())} bytes; cache hits {int((sources_manifest.cache == 'hit').sum())}, downloads {int((sources_manifest.cache == 'miss').sum())}", flush=True)
display(sources_manifest[["document", "url", "bytes", "sha256", "retrieved_at_utc", "cache"]])

# %% [markdown]
# ### 3.2 Facts
# Match every fact pattern against its document's normalised text and keep the page and snippet behind each number.

# %%
# Read the power, draw and leak facts.
fact_rows, FACT = [], {}
pages = {}
leak_cfg = model_cfg["leak"]
fact_specs = dict(sources_cfg["facts"])
fact_specs["leak_high"] = {"path": records[leak_cfg["high"]["record"]] / leak_cfg["high"]["file"], "kind": "pdf", "pattern": leak_cfg["high"]["pattern"], "note": leak_cfg["high"]["note"]}
for name, f in tqdm(list(fact_specs.items()), desc="facts"):
    path, kind = (f["path"], f["kind"]) if "path" in f else (DOCS[f["document"]]["path"], DOCS[f["document"]]["kind"])
    if path not in pages:
        pages[path] = ds.document_pages(path, kind)
    hit = ds.find_fact(pages[path], f["pattern"])
    values = [ds.number(g) * float(f.get("scale", 1.0)) for g in hit["groups"]]
    FACT[name] = values
    fact_rows.append({"fact": name, "document": f.get("document", path.name), "values": values, "page": hit["page"], "snippet": hit["snippet"], "note": f.get("note", "")})
    print(f"[facts] {name} = {values} from {path.name} page {hit['page']}", flush=True)
facts = pd.DataFrame(fact_rows)
facts.to_csv(TABLES / "facts.csv", index=False)
LEAK = {"low": float(leak_cfg["low"]["value"]), "high": FACT["leak_high"][0]}
LEAK["reference"] = LEAK[leak_cfg["reference"]]
print(f"[facts] {len(facts)} facts matched; leak bracket {LEAK}", flush=True)
display(facts[["fact", "document", "values", "page"]])

# %% [markdown]
# ### 3.3 Coating Tables
# Read every named table of Henninger 1984 and of the decoded Kauder 2005, and the CP3 run's Si-coated Kapton values.

# %%
# Read the coating tables.
TABLES_BY_SOURCE = {}
for rep, spec in tqdm(list(sources_cfg["coating_tables"].items()), desc="coating reports"):
    doc = sources_cfg["documents"][spec["document"]]
    TABLES_BY_SOURCE[rep] = coatings.read_tables(DOCS[spec["document"]]["path"], spec["tables"], spec["reader"], int(doc.get("glyph_shift", 0)))
    print(f"[coatings] {rep}: {', '.join(f'{k} {len(v)} rows' for k, v in TABLES_BY_SOURCE[rep].items())}", flush=True)
spot_in = pf.cp3_spot_inputs(CP3_ROOT / "outputs/tables")
TABLES_BY_SOURCE["cp3"] = {"si_coating": pd.DataFrame([{"item": f"Si-coated Kapton, absorptance {a}", "alpha_lo": a, "alpha_hi": a, "eps_lo": spot_in["si_emittance"], "eps_hi": spot_in["si_emittance"],
                                                         "alpha_s": a, "epsilon_n": spot_in["si_emittance"], "line": 0, "raw_line": "CP3 inputs.csv: Si side absorptance bracket and Si side emittance (TFAWS 2023)"} for a in spot_in["si_alpha"]])}
coating_rows = pd.concat([t.assign(source=s, table=n) for s, tabs in TABLES_BY_SOURCE.items() for n, t in tabs.items()], ignore_index=True)
coating_rows.to_csv(TABLES / "coating_rows.csv", index=False)
print(f"[coatings] {len(coating_rows)} rows over {coating_rows.groupby(['source', 'table']).ngroups} tables written to {TABLES / 'coating_rows.csv'}", flush=True)
display(coating_rows.groupby(["source", "table"]).agg(rows=("item", "size"), alpha_min=("alpha_lo", "min"), alpha_max=("alpha_hi", "max"), eps_min=("eps_lo", "min"), eps_max=("eps_hi", "max")))

# %% [markdown]
# ### 3.4 Coating Cases
# Per class the coldest pairing, the reference row and the hottest pairing among the rows its selectors take.

# %%
# Select each class's cases.
CASE, case_rows = {}, []
for cls, spec in tqdm(list(model_cfg["classes"].items()), desc="classes"):
    rows = sm.class_rows(TABLES_BY_SOURCE, spec["rows"])
    CASE[cls] = sm.coating_cases(rows)
    for case, r in CASE[cls].items():
        case_rows.append({"class": cls, "kind": spec["kind"], "case": case, **r})
coating_cases = pd.DataFrame(case_rows)
coating_cases.to_csv(TABLES / "coating_cases.csv", index=False)
print(f"[cases] {coating_cases['class'].nunique()} classes x 3 cases; ratio range {coating_cases.ratio.min():.3f} to {coating_cases.ratio.max():.3f}", flush=True)
display(coating_cases[["class", "kind", "case", "source", "table", "item", "alpha_s", "epsilon_n", "ratio", "candidates"]])

# %% [markdown]
# ## 4. JWST Model
# Prove the release carries the geometry CP3 solved and record its material bindings, place the CP3 set points on it and give every other triangle its class, interior, power and draw.

# %% [markdown]
# ### 4.1 Identity
# Hash the world triangles and the per-face material bindings of every top-level root on the release CP3 solved and on the current release.

# %%
# Compare geometry and bindings of the two releases.
sampler.set_phase("jwst_model")
jwst_cfg = yaml.safe_load(JWST_CONFIG.read_text(encoding="utf-8"))
membranes, copies = jwst_cfg["membranes"]["prims"], jwst_cfg["membranes"]["coated_copies"]
jroots = sorted({"/".join(o.split("/")[:3]) for o in st.scene_faces(JWST_SCENE)["owner"]})
print(f"[jwst identity] hashing {len(jroots)} roots on {JWST_PRIOR_SCENE.name} and {JWST_SCENE.name}", flush=True)
t0 = time.perf_counter()
dig_prior, dig_now = st.identity_digests(JWST_PRIOR_SCENE, jroots), st.identity_digests(JWST_SCENE, jroots)
identity = pd.DataFrame([{"root": r, "geometry_prior": dig_prior[r]["geometry"][:16], "geometry_now": dig_now[r]["geometry"][:16], "geometry_identical": dig_prior[r]["geometry"] == dig_now[r]["geometry"],
                          "binding_prior": dig_prior[r]["binding"][:16], "binding_now": dig_now[r]["binding"][:16], "binding_identical": dig_prior[r]["binding"] == dig_now[r]["binding"],
                          "cp3_membrane_root": any(r == "/".join(p.split("/")[:3]) for p in membranes + copies)} for r in jroots])
identity.to_csv(TABLES / "jwst_identity.csv", index=False)
print(f"[jwst identity] geometry identical {int(identity.geometry_identical.sum())} of {len(identity)}, bindings identical {int(identity.binding_identical.sum())} of {len(identity)}, changed bindings {identity.loc[~identity.binding_identical, 'root'].tolist()} in {time.perf_counter() - t0:.1f} s", flush=True)
display(identity)

# %% [markdown]
# ### 4.2 CP3 Set Points
# Rebuild the CP3 patch numbering on the release, give every membrane and coated-copy triangle its cell (the nearest within one CP3 patch edge when its centroid overhangs the layer) and every core-profile triangle its band.

# %%
# Place the CP3 set points.
t0 = time.perf_counter()
JS = st.jwst_cp3_sets(JWST_SCENE, CP3_ROOT, JWST_CONFIG, CORE_BANDS, NEAREST_M, log=lambda m: print(m, flush=True))
jf = JS["faces"]
j_tris, j_owner, j_mat = jf["tris"] * jf["meters_per_unit"], jf["owner"], jf["material"]
j_top = np.array(["/".join(o.split("/")[:3]) for o in j_owner])
bodies_rec = pd.read_csv(CP3_ROOT / "outputs/tables/bodies.csv")
rec_counts = {"bus": int(bodies_rec.loc[bodies_rec.role == "boundary at the bus temperature", "triangles"].sum()), "telescope_side": int(bodies_rec.loc[bodies_rec.role == "boundary at the telescope-side temperature", "triangles"].sum()),
              "core_profile": int(bodies_rec.loc[bodies_rec.role == "boundary on the core profile", "triangles"].sum())}
now_counts = {"bus": int(st.under(j_owner, jwst_cfg["boundaries"][0]["prims"]).sum()), "telescope_side": int(st.under(j_owner, jwst_cfg["boundaries"][1]["prims"]).sum()), "core_profile": int((JS["band"] >= 0).sum())}
jwst_bodies = pd.DataFrame([{"body": k, "triangles": now_counts[k], "record_triangles": rec_counts[k], "matches_record": now_counts[k] == rec_counts[k]} for k in rec_counts])
FLOOR_K["jwst"] = float(os.environ.get(JCFG["floor"]["env"], str(JS["ends"][JCFG["floor"]["end"]][JCFG["floor"]["cp3"]])))
print(f"[jwst cp3] floor {FLOOR_K['jwst']} K, the CP3 {JCFG['floor']['cp3']} at its {JCFG['floor']['end']} end unless {JCFG['floor']['env']} is set", flush=True)
jwst_bodies.to_csv(TABLES / "jwst_bodies.csv", index=False)
layer_scale = pd.DataFrame([{"layer": k, **{e: v[e] for e in ("low", "high")}, "stats": ", ".join(v["stats"])} for k, v in JS["layer_scale"].items()])
layer_scale.to_csv(TABLES / "jwst_layer_scale.csv", index=False)
# where the v4 rebinding sits: a ThermalBlanket triangle beyond the last membrane along the stack normal is on the telescope side
pf_prior = st.scene_faces(JWST_PRIOR_SCENE)
rebound = (pf_prior["material"] != j_mat) & (pf_prior["owner"] == j_owner)
j_area = st.tri_area(j_tris)
rebind = pd.DataFrame({"owner": j_owner[rebound], "prior": pf_prior["material"][rebound], "now": j_mat[rebound], "area_m2": j_area[rebound], "telescope_side_core": JS["band"][rebound] >= 0})
rebind_summary = rebind.groupby(["prior", "now", "telescope_side_core"], as_index=False).agg(triangles=("area_m2", "size"), area_m2=("area_m2", "sum"))
rebind_summary.to_csv(TABLES / "jwst_rebinding.csv", index=False)
print(f"[jwst cp3] bodies {now_counts} against the record {rec_counts}; rebound triangles {int(rebound.sum())} over {float(j_area[rebound].sum()):.2f} m2 in {time.perf_counter() - t0:.1f} s", flush=True)
display(jwst_bodies)
display(layer_scale)
display(rebind_summary)

# %% [markdown]
# ### 4.3 Roles, Coatings & Interiors
# Membrane cells and core bands are set points; every other triangle is solved with its class's case coating, its body's interior behind a blanket, the bus radiators' dissipation and the array's draw.

# %%
# Build the JWST target model.
n_patch = len(JS["patch_k"]["reference"])
END = ("low", "reference", "high")
role = np.full(len(j_tris), ts.ROLE_SOLVED)
body = np.zeros(len(j_tris), dtype=np.int64)
mem, core = JS["layer"] > 0, JS["band"] >= 0
role[mem | core] = ts.ROLE_BOUNDARY
body[mem], body[core] = JS["patch"][mem], n_patch + JS["band"][core]
# CP3's telescope-side bodies keep its boundary at the OTIS 2019 goals, and bare metal mounted on the bus keeps CP3's bus boundary, the conducted limit (D-apmc5-898)
n_bound = n_patch + len(JS["band_k"]["reference"])
tele = st.under(j_owner, jwst_cfg["boundaries"][1]["prims"]) & (role == ts.ROLE_SOLVED)
primary = tele & st.under(j_owner, JCFG["primary_mirror_prims"])
fit = st.under(j_owner, jwst_cfg["boundaries"][0]["prims"]) & np.isin(j_mat, JCFG["conducted_fittings"]["classes"]) & (role == ts.ROLE_SOLVED)
role[tele | fit] = ts.ROLE_BOUNDARY
body[tele & ~primary], body[primary], body[fit] = n_bound, n_bound + 1, n_bound + 2
print(f"[jwst boundaries] telescope side {int((tele & ~primary).sum())} triangles {float(j_area[tele & ~primary].sum()):.2f} m2 at CP3 cold_k {[JS['ends'][e]['cold_k'] for e in END]} K; primary mirror {int(primary.sum())} triangles {float(j_area[primary].sum()):.2f} m2 at CP3 top_k (OTIS pm_range_k) {[JS['ends'][e]['top_k'] for e in END]} K; bus-mounted {JCFG['conducted_fittings']['classes']} {int(fit.sum())} triangles {float(j_area[fit].sum()):.2f} m2 at CP3 bus_k {[JS['ends'][e]['bus_k'] for e in END]} K", flush=True)
unclassed = sorted(set(j_mat[role == ts.ROLE_SOLVED]) - set(model_cfg["classes"]))
if unclassed:
    raise ValueError(f"solved JWST materials with no class in {MODEL_CONFIG}: {unclassed}")
kind = np.where(role == ts.ROLE_SOLVED, pd.Series(j_mat).map({m: c["kind"] for m, c in model_cfg["classes"].items()}).fillna("set_point").to_numpy(), "set_point").astype(str)
j_coats = {case: tuple(np.where(role == ts.ROLE_SOLVED, pd.Series(j_mat).map({m: CASE[m][case][f] for m in set(j_mat) & set(CASE)}).fillna(0.0).to_numpy(), 0.0) for f in ("alpha_s", "epsilon_n")) for case in sm.CASES}
mm = JS["membrane"]
j_other_eps = {e: np.where(tele, JS["ends"][e]["cold_eps"], np.where(fit, JS["ends"][e]["bus_eps"], JS["ends"][e]["core_eps"])) for e in END}
j_bound_eps = {e: (np.where(mem, mm["eps_front"], j_other_eps[e]), np.where(mem, mm["eps_back"], j_other_eps[e])) for e in END}
j_reflect = {e: (np.where(mem, mm["alpha_front"][e], 1.0), np.where(mem, mm["alpha_back"][e], 1.0)) for e in END}
j_tbound = {e: np.r_[JS["patch_k"][e], JS["band_k"][e], JS["ends"][e]["cold_k"], JS["ends"][e]["top_k"], JS["ends"][e]["bus_k"]] for e in END}
j_interior = {e: np.full(len(j_tris), np.nan) for e in END}
for spec in tqdm(JCFG["interiors"], desc="jwst interiors"):
    m = st.under(j_owner, spec["prims"]) & (role == ts.ROLE_SOLVED)
    for e in END:
        j_interior[e][m] = JS["ends"][e][spec["cp3"]]
j_power = [{"name": p["name"], "mask": (j_mat == p["class"]) & st.under(j_owner, p["prims"]) & (role == ts.ROLE_SOLVED), "low": FACT[p["low"]][0], "high": FACT[p["high"]][0]} for p in JCFG["power"]]
j_draw = [{"name": p["name"], "mask": (j_mat == p["class"]) & st.under(j_owner, p["prims"]) & (role == ts.ROLE_SOLVED), "low": FACT[p["low"]][0], "high": FACT[p["high"]][0]} for p in JCFG["draw"]]
j_outward = ts.closed_owner(j_tris, j_owner, KNOBS["weld_m"])
j_sign = np.array([j_outward[o] for o in j_owner])
# the coated copies are the same film's coated face 2 mm sunward (D-apmc5-337); CP3 traced the five membranes only, so the copies take their layer's cells and stay out of the ray meshes
JM = sm.TargetModel("jwst", j_tris, j_owner, j_mat, role, body, j_sign, j_coats, j_bound_eps, j_tbound, kind, j_interior, j_power, j_draw, KNOBS["weld_m"], boundary_reflects=j_reflect, untraced=st.under(j_owner, copies))
# the boom's segments are one structure the scene splits with modelled gaps, so segments within the gap conduct as one part (D-apmc5-901)
JM.part_key = st.assembly_keys(j_tris, j_owner, JCFG["conducted_assemblies"]["prims"], float(os.environ.get("DT_SURFACE_ASSEMBLY_GAP_M", JCFG["conducted_assemblies"]["gap_m"])))
_assembled = np.char.find(JM.part_key.astype(str), "#assembly") >= 0
print(f"[jwst assemblies] prefixes {JCFG['conducted_assemblies']['prims']} gap {JCFG['conducted_assemblies']['gap_m']} m: {len(set(j_owner[_assembled]))} prims in {len(set(JM.part_key[_assembled]))} assemblies over {float(j_area[_assembled].sum()):.2f} m2", flush=True)
JSUN = np.asarray(JS["stack_normal"], dtype=np.float64)
J_IRR = float(spot_in["irradiance_w_m2"])
jwst_roles = pd.DataFrame({"body": j_top, "material": j_mat, "kind": kind, "area_m2": j_area, "interior": np.isfinite(j_interior["reference"]), "closed": j_sign != 0})
jwst_classes = jwst_roles.groupby(["body", "material", "kind"], as_index=False).agg(triangles=("area_m2", "size"), area_m2=("area_m2", "sum"), interior=("interior", "any"), closed_share=("closed", "mean"))
jwst_classes.to_csv(TABLES / "jwst_classes.csv", index=False)
print(f"[jwst model] {len(j_tris)} triangles, {j_area.sum():.1f} m2: set points {j_area[role == 1].sum():.1f} m2 ({n_patch} CP3 cells, {CORE_BANDS} bands), solved {j_area[role == 0].sum():.1f} m2; edge pairs {len(JM.pairs)}", flush=True)
print(f"[jwst model] power {[(p['name'], p['low'], p['high'], float(j_area[p['mask']].sum())) for p in j_power]}; draw {[(p['name'], p['low'], p['high'], float(j_area[p['mask']].sum())) for p in j_draw]}; irradiance {J_IRR:.2f} W/m2 along {JSUN.round(4).tolist()}", flush=True)
display(jwst_classes)

# %% [markdown]
# ### 4.4 Sealed Surfaces
# A patch side whose infrared rays end unresolved more often than the enclosed share is sealed inside another solid, and a group of sides whose traced infrared never leaves it is a sealed cavity; both are exempt and the network is rebuilt until neither remains.

# %%
# Seal the JWST network at the reference case.
sampler.set_phase("jwst_sealed")
K = dict(KNOBS)
jwst_sealed = pd.DataFrame(JM.seal(K, ENCLOSED_FRAC, SEAL_ROUNDS, log=lambda m: print(m, flush=True)))
jwst_sealed.to_csv(TABLES / "jwst_sealed.csv", index=False)
print(f"[jwst sealed] {len(jwst_sealed)} rounds; sealed triangles {int(JM.enclosed.sum())} over {float(j_area[JM.enclosed].sum()):.3f} m2, cavity sides {int(JM.cavity.sum())} over {float((j_area[:, None] * JM.cavity).sum()):.3f} m2", flush=True)
display(jwst_sealed.drop(columns=["sealed_owners"]))

# %% [markdown]
# ## 5. Roman Model
# Read Roman's set points, leak interiors, irradiance and attitude from their documents as the v1 map names them, then give every triangle its role, class, interior, power and draw.

# %% [markdown]
# ### 5.1 Set Points, Irradiance & Attitude
# Each set point from its statement, the bus interior from the Roman technical repository, the irradiance at Roman's epoch distance and the epoch elongation from the sealed Horizons states.

# %%
# Read the Roman inputs of the v1 map.
sampler.set_phase("roman_model")
rsrc = lambda key: Path(roman_cfg["sources"]["record"]) / roman_cfg["sources"][key]  # noqa: E731


def statement(source, pattern):
    """The first number a source document states in the given pattern, read as the v1 map read it."""
    import re

    text = subprocess.run(["pdftotext", str(rsrc(source)), "-"], capture_output=True, text=True, check=True).stdout
    found = re.findall(pattern, text)
    if not found:
        raise ValueError(f"{source} states nothing matching {pattern!r}")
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
    import ast

    return [ds.number(v) for v in ast.literal_eval(table[(table.source_id == source) & (table.fact == name)]["values"].iloc[0])]


r_facts = pd.read_csv(rsrc("facts"))
sun_cfg = roman_cfg["sun"]["irradiance"]
facts_sun = pd.read_csv(sun_cfg["record"])
vd = TABLES_BY_SOURCE["henninger_1984"]["vapor_deposited"].set_index("item")
bounds = []
for b in tqdm(roman_cfg["boundaries"], desc="boundary set points"):
    t = b["temperature_k"]
    lo_k, hi_k = (statement(t["low"]["source"], t["low"]["pattern"]), statement(t["high"]["source"], t["high"]["pattern"])) if "low" in t else (statement(t["source"], t["pattern"]),) * 2
    e = b["emittance"]
    bounds.append({"name": b["name"], "prims": b["prims"], "t_low_k": lo_k, "t_high_k": hi_k, "eps_low": float(vd.loc[e["low"]["item"], e["low"]["field"]]), "eps_high": float(e["high"]["value"])})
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
R_IRR = s1au * (a_earth_km / (r_au * AU_KM)) ** 2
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


def beam(elongation_deg):
    """Direction the sunlight travels in the asset frame at one elongation from the calibrated boresight."""
    e = np.radians(elongation_deg)
    return -(np.cos(e) * b_ax + np.sin(e) * u_ax)


roman_inputs = pd.DataFrame([*[{"input": f"{b['name']} temperature (K)", "value": [b["t_low_k"], b["t_high_k"]]} for b in bounds], *[{"input": f"{b['name']} emittance bound", "value": [b["eps_low"], b["eps_high"]]} for b in bounds],
                             *[{"input": f"interior of {', '.join(i['prims'])} (K)", "value": i["t_k"]} for i in interiors], {"input": "solar irradiance at Roman (W/m2)", "value": R_IRR}, {"input": "elongations (deg)", "value": list(ATTITUDES.values())}])
roman_inputs.to_csv(TABLES / "roman_inputs.csv", index=False)
print(f"[roman inputs] set points {[(b['name'], b['t_low_k'], b['t_high_k']) for b in bounds]}; interiors {[(i['prims'][0], i['t_k']) for i in interiors]}; irradiance {R_IRR:.2f} W/m2 at {r_au:.6f} AU; elongations {ATTITUDES}", flush=True)
display(roman_inputs)

# %% [markdown]
# ### 5.2 Roles, Coatings & Interiors
# The mirrors and instrument carrier hold their set points; every other class the map lists is solved, the coronagraph enclosure rejecting the instrument's power and the array's cells delivering its draw.

# %%
# Build the Roman target model.
rf = st.scene_faces(ROMAN_SCENE)
r_tris, r_owner, r_mat = rf["tris"] * rf["meters_per_unit"], rf["owner"], rf["material"]
r_area = st.tri_area(r_tris)
r_top = np.array(["/".join(o.split("/")[:3]) for o in r_owner])
r_role = np.full(len(r_tris), ts.ROLE_SOLVED)
r_body = np.zeros(len(r_tris), dtype=np.int64)
for k, b in enumerate(tqdm(bounds, desc="roman set-point bodies")):
    m = st.under(r_owner, b["prims"])
    r_role[m], r_body[m] = ts.ROLE_BOUNDARY, k
unclassed = sorted(set(r_mat[r_role == ts.ROLE_SOLVED]) - set(RCFG["solved_classes"]))
if unclassed:
    raise ValueError(f"solved Roman materials outside the map's solved classes: {unclassed}")
r_kind = np.where(r_role == ts.ROLE_SOLVED, pd.Series(r_mat).map({m: c["kind"] for m, c in model_cfg["classes"].items()}).fillna("set_point").to_numpy(), "set_point").astype(str)
r_coats = {case: tuple(np.where(r_role == ts.ROLE_SOLVED, pd.Series(r_mat).map({m: CASE[m][case][f] for m in set(r_mat) & set(CASE)}).fillna(0.0).to_numpy(), 0.0) for f in ("alpha_s", "epsilon_n")) for case in sm.CASES}
r_eps_end = {"low": np.array([bounds[k]["eps_low"] for k in r_body]), "high": np.array([bounds[k]["eps_high"] for k in r_body])}
r_eps_end["reference"] = r_eps_end["high"]
r_bound_eps = {e: (r_eps_end[e], r_eps_end[e]) for e in END}
r_tbound = {"low": [b["t_low_k"] for b in bounds], "high": [b["t_high_k"] for b in bounds]}
r_tbound["reference"] = r_tbound["high"]
r_int = np.full(len(r_tris), np.nan)
for i in tqdm(list(reversed(interiors)), desc="roman interiors"):
    r_int[st.under(r_owner, i["prims"]) & (r_role == ts.ROLE_SOLVED)] = i["t_k"]
r_interior = dict.fromkeys(END, r_int)
r_power = [{"name": p["name"], "mask": (r_mat == p["class"]) & st.under(r_owner, p["prims"]) & (r_role == ts.ROLE_SOLVED), "low": FACT[p["low"]][0], "high": FACT[p["high"]][0]} for p in RCFG["power"]]
r_draw = [{"name": p["name"], "mask": (r_mat == p["class"]) & st.under(r_owner, p["prims"]) & (r_role == ts.ROLE_SOLVED), "low": FACT[p["low"]][0], "high": FACT[p["high"]][0]} for p in RCFG["draw"]]
r_outward = ts.closed_owner(r_tris, r_owner, KNOBS["weld_m"])
r_sign = np.array([r_outward[o] for o in r_owner])
RM = sm.TargetModel("roman", r_tris, r_owner, r_mat, r_role, r_body, r_sign, r_coats, r_bound_eps, r_tbound, r_kind, r_interior, r_power, r_draw, KNOBS["weld_m"])
roman_roles = pd.DataFrame({"body": r_top, "material": r_mat, "kind": r_kind, "area_m2": r_area, "interior": np.isfinite(r_int), "closed": r_sign != 0})
roman_classes = roman_roles.groupby(["body", "material", "kind"], as_index=False).agg(triangles=("area_m2", "size"), area_m2=("area_m2", "sum"), interior=("interior", "any"), closed_share=("closed", "mean"))
roman_classes.to_csv(TABLES / "roman_classes.csv", index=False)
print(f"[roman model] {len(r_tris)} triangles, {r_area.sum():.1f} m2: set points {r_area[r_role == 1].sum():.1f} m2, solved {r_area[r_role == 0].sum():.1f} m2; edge pairs {len(RM.pairs)}", flush=True)
print(f"[roman model] power {[(p['name'], p['low'], p['high'], float(r_area[p['mask']].sum())) for p in r_power]}; draw {[(p['name'], p['low'], p['high'], float(r_area[p['mask']].sum())) for p in r_draw]}", flush=True)
display(roman_classes)

# %% [markdown]
# ### 5.3 Sealed Surfaces
# The same sealing rule as JWST's, at Roman's reference case.

# %%
# Seal the Roman network.
sampler.set_phase("roman_sealed")
roman_sealed = pd.DataFrame(RM.seal(K, ENCLOSED_FRAC, SEAL_ROUNDS, log=lambda m: print(m, flush=True)))
roman_sealed.to_csv(TABLES / "roman_sealed.csv", index=False)
print(f"[roman sealed] {len(roman_sealed)} rounds; sealed triangles {int(RM.enclosed.sum())} over {float(r_area[RM.enclosed].sum()):.3f} m2, cavity sides {int(RM.cavity.sum())} over {float((r_area[:, None] * RM.cavity).sum()):.3f} m2", flush=True)
display(roman_sealed.drop(columns=["sealed_owners"]))

# %% [markdown]
# ## 6. Solves
# Converge both reference states over the patch and ray ladders, then solve every bracket case and carry each side's coldest and hottest value.

# %% [markdown]
# ### 6.1 Helpers
# The case grid of each target, its body-side means and the per-side bracket accumulator.

# %%
# Define the per-target solve helpers; nothing to show until a solve calls them.
TARGETS = {"jwst": {"model": JM, "top": j_top, "area": j_area, "sun": {"cp3_normal": JSUN}, "irradiance": J_IRR},
           "roman": {"model": RM, "top": r_top, "area": r_area, "sun": {k: beam(v) for k, v in ATTITUDES.items()}, "irradiance": R_IRR}}


def body_means(tm, net, node_t, end, top):
    """Area-weighted mean temperature of each top-level body's solved faces, per side."""
    front, back = tm.faces(net, node_t, end)
    solved = net.role == ts.ROLE_SOLVED
    n = int(solved.sum())
    faces = pd.DataFrame({"body": np.r_[top[solved], top[solved]], "side": np.repeat(["front", "back"], n), "t": np.r_[front[solved], back[solved]], "w": np.r_[tm.area[solved], tm.area[solved]]})
    faces = faces[np.isfinite(faces.t)].assign(tw=lambda d: d.t * d.w)
    sums = faces.groupby(["body", "side"])[["tw", "w"]].sum()
    return {f"{b}:{s}": float(v) for (b, s), v in (sums.tw / sums.w).items()}


def combos(name):
    """The reference and every bracket case of a target: coating case, set-point end, leak end, attitude, power end and draw end."""
    atts = list(TARGETS[name]["sun"])
    ref = [("reference", "reference", "reference", atts[0], "high", "low")]
    grid = [(c, e, le, a, "low" if c == "cold" else "high", "high" if c == "cold" else "low") for c in ("cold", "hot") for e in ("low", "high") for le in ("low", "high") for a in atts]
    return ref + grid


print(f"[solve helpers] cases per target: {{'jwst': {len(combos('jwst'))}, 'roman': {len(combos('roman'))}}}", flush=True)
print(f"[solve helpers] attitudes {{'jwst': {list(TARGETS['jwst']['sun'])}, 'roman': {list(TARGETS['roman']['sun'])}}}; irradiance JWST {J_IRR:.2f} W/m2, Roman {R_IRR:.2f} W/m2", flush=True)
print(f"[solve helpers] reference case {combos('jwst')[0]}; first bracket case {combos('roman')[1]}", flush=True)

# %% [markdown]
# ### 6.2 Patch & Ray Ladders
# The reference state of each target at every patch edge with the production rays, then at every ray count on the production patches, compared by body-side area-weighted mean.

# %%
# Run the convergence ladders.
sampler.set_phase("ladders")
ladder_rows, means, recip = [], {}, {}
for name, tgt in tqdm(list(TARGETS.items()), desc="ladder targets"):
    tm = tgt["model"]
    att = next(iter(tgt["sun"]))
    for kind_l, values in (("patch", PATCH_LADDER), ("rays", RAY_LADDER)):
        for v in tqdm(values, desc=f"{name} {kind_l} ladder", leave=False):
            t0 = time.perf_counter()
            k_l = {**K, "ir_rays": v} if kind_l == "rays" else dict(K)
            net = tm.network("reference", "reference", v if kind_l == "patch" else K["patch_m"])
            frac, xinfo = net.exchange(k_l)
            node_t, bal, _ = tm.solve(net, frac, tgt["sun"][att], tgt["irradiance"], k_l, "reference", LEAK["reference"], "high", "low", FLOOR_K[name])
            means[(name, kind_l, v)] = body_means(tm, net, node_t, "reference", tgt["top"])
            recip[(name, kind_l, v)] = net.reciprocity(frac)
            ladder_rows.append({"target": name, "ladder": kind_l, "value": v, "nodes": net.n_node, "seconds": time.perf_counter() - t0, "reciprocity": recip[(name, kind_l, v)], "closure": bal["closure"],
                                "solve_residual": bal["solve_residual"], "node_balance_max": bal["node_balance_max"], "t_min_k": float(np.nanmin(node_t)), "t_max_k": float(np.nanmax(node_t))})
            # one exchange lives on the device at a time
            del net, frac
            cp.get_default_memory_pool().free_all_blocks()
            print(f"[ladder] {name} {kind_l} {v}: {ladder_rows[-1]['nodes']} nodes, reciprocity {ladder_rows[-1]['reciprocity']:.4f}, closure {bal['closure']:+.1e}, residual {bal['solve_residual']:.1e}, T {ladder_rows[-1]['t_min_k']:.1f}-{ladder_rows[-1]['t_max_k']:.1f} K in {ladder_rows[-1]['seconds']:.1f} s", flush=True)
ladders = pd.DataFrame(ladder_rows)
ladders.to_csv(TABLES / "ladders.csv", index=False)
conv_rows = []
for name in TARGETS:
    for kind_l, values, tol in (("patch", PATCH_LADDER, GATE_PATCH_K), ("rays", RAY_LADDER, GATE_RAY_K)):
        a, b = means[(name, kind_l, values[-2])], means[(name, kind_l, values[-1])]
        for side in sorted(set(a) | set(b)):
            change = abs(a[side] - b[side]) if side in a and side in b else np.inf
            conv_rows.append({"target": name, "ladder": kind_l, "side": side, "change_k": change, "tolerance_k": tol, "converged": change <= tol})
convergence = pd.DataFrame(conv_rows)
convergence.to_csv(TABLES / "convergence.csv", index=False)
print(f"[ladders] largest body-side change per target and ladder: {convergence.groupby(['target', 'ladder']).change_k.max().round(3).to_dict()}; unconverged {convergence.loc[~convergence.converged, ['target', 'ladder', 'side']].values.tolist()}", flush=True)
display(ladders)
display(convergence.sort_values("change_k", ascending=False).head(20))

# %% [markdown]
# ### 6.3 Bracket Cases
# Every case of each target on the production network, each side's coldest and hottest value carried, the reference kept for the state.

# %%
# Solve every case of both targets.
sampler.set_phase("cases")
case_out, REF, BRACKET, LISS = [], {}, {}, []
for name, tgt in tqdm(list(TARGETS.items()), desc="case targets"):
    tm = tgt["model"]
    nt = len(tm.tris)
    lo, hi = np.full((nt, 2), np.inf), np.full((nt, 2), -np.inf)
    exchanges = {}
    # cases run grouped by their exchange, which is freed from the device before the next is traced
    for coat, end, leak_end, att, pend, dend in tqdm(sorted(combos(name), key=lambda c: (c[0] != "reference", c[0], c[1])), desc=f"{name} cases", leave=False):
        key = (coat, end)
        if key not in exchanges:
            exchanges.clear()
            cp.get_default_memory_pool().free_all_blocks()
            t0 = time.perf_counter()
            net = tm.network(coat, end, K["patch_m"])
            exchanges[key] = (net, net.exchange(K, log=None)[0])
            print(f"[cases] {name} exchange {key}: {net.n_node} nodes in {time.perf_counter() - t0:.1f} s, device pool {cp.get_default_memory_pool().used_bytes() / 2**30:.2f} GiB", flush=True)
        net, frac = exchanges[key]
        node_t, bal, flags = tm.solve(net, frac, tgt["sun"][att], tgt["irradiance"], K, end, LEAK[leak_end], pend, dend, FLOOR_K[name])
        front, back = tm.faces(net, node_t, end)
        lo = np.fmin(lo, np.c_[front, back])
        hi = np.fmax(hi, np.c_[front, back])
        tri = tm.node_first_tri(net)
        row = {"target": name, "coating": coat, "end": end, "leak": leak_end, "eps_star": LEAK[leak_end], "attitude": att, "power": pend, "draw": dend,
               **bal, "t_min_k": float(np.nanmin(node_t)), "t_max_k": float(np.nanmax(node_t))}
        if name == "roman":
            bus_blanket = (tgt["top"][tri] == "/World/Bus") & (tm.kind[tri] == "blanket")
            q_lit = net.solar(tgt["sun"][att], tgt["irradiance"], K)[0] > 0
            row["bus_blanket_lit_max_k"] = float(np.nanmax(node_t[bus_blanket & q_lit])) if (bus_blanket & q_lit).any() else np.nan
            row["bus_blanket_unlit_min_k"] = float(np.nanmin(node_t[bus_blanket & ~q_lit])) if (bus_blanket & ~q_lit).any() else np.nan
        case_out.append(row)
        print(f"[cases] {name} {coat}/{end}/leak {leak_end}/{att}/power {pend}/draw {dend}: absorbed {bal['solar_absorbed_w'] / 1e3:.2f} kW, power {bal['power_w']:.0f} W, heater {bal['heater_w']:.1f} W, "
              f"closure {bal['closure']:+.1e}, residual {bal['solve_residual']:.1e}, node balance {bal['node_balance_max']:.1e}, unreached {bal['unreached_nodes']}, cavity {bal['cavity_nodes']}, in-plane {bal['in_plane_merged_nodes']}, held {bal['held_unknowns']}, "
              f"T {row['t_min_k']:.1f}-{row['t_max_k']:.1f} K", flush=True)
        if coat == "reference":
            REF[name] = {"net": net, "node_t": node_t, "bal": bal, "flags": flags, "front": front, "back": back, "end": end}
    BRACKET[name] = (lo, hi)
    exchanges.clear()
    del net, frac
    cp.get_default_memory_pool().free_all_blocks()
cases = pd.DataFrame(case_out)
cases.to_csv(TABLES / "cases.csv", index=False)
print(f"[cases] {len(cases)} solves; largest residual {cases.solve_residual.max():.2e}, closure {cases.closure.abs().max():.2e}, node balance {cases.node_balance_max.max():.2e}, unreached nodes {int(cases.unreached_nodes.max())}", flush=True)
display(cases[["target", "coating", "end", "leak", "attitude", "solar_absorbed_w", "power_w", "drawn_w", "heater_w", "closure", "solve_residual", "node_balance_max", "unreached_nodes", "held_unknowns", "t_min_k", "t_max_k"]].round(6))

# %% [markdown]
# #### 6.3.1 Comparators
# Roman's bus blanket hottest sunlit and coldest unlit node against NASA's sun shade values, and each JWST layer's CP3 statistics against the bracket of its cells.

# %%
# Compare the brackets with the published and CP3 values.
liss = fact(r_facts, roman_cfg["validation"]["liss"]["statement"]["source"], roman_cfg["validation"]["liss"]["statement"]["fact"])
published = {"lit_max": liss[1] + 273.15, "unlit_min": -liss[3] + 273.15}
rc = cases[cases.target == "roman"]
roman_bracket = {"lit_max": (float(rc.bus_blanket_lit_max_k.min()), float(rc.bus_blanket_lit_max_k.max())), "unlit_min": (float(rc.bus_blanket_unlit_min_k.min()), float(rc.bus_blanket_unlit_min_k.max()))}
lo_j, hi_j = BRACKET["jwst"]
bracket_cp3 = pd.read_csv(CP3_ROOT / "outputs/tables/bracket.csv")
# each membrane cell's bracket as the state carries it on its triangles, gathered back onto the CP3 patches with their areas, against every CP3 layer statistic over its cases
cell_lo = pd.Series(np.fmin(lo_j[mem, 0], lo_j[mem, 1])).groupby(JS["patch"][mem]).min()
cell_hi = pd.Series(np.fmax(hi_j[mem, 0], hi_j[mem, 1])).groupby(JS["patch"][mem]).max()
layer_rows = []
for lay in tqdm(range(1, 6), desc="jwst layers"):
    cells_l = np.flatnonzero(JS["patch_layer"] == lay)
    c_lo, c_hi, c_a = cell_lo.reindex(cells_l).to_numpy(), cell_hi.reindex(cells_l).to_numpy(), JS["patch_area_m2"][cells_l]
    for stat in JS["layer_scale"][lay]["stats"]:
        vals = bracket_cp3[stat]
        need = (float(vals.min()), float(vals.max()))
        if stat.endswith("_max"):
            state_rng = (float(np.nanmax(c_lo)), float(np.nanmax(c_hi)))
        elif stat.endswith("_min"):
            state_rng = (float(np.nanmin(c_lo)), float(np.nanmin(c_hi)))
        else:
            state_rng = (float(np.nansum(c_lo * c_a) / c_a.sum()), float(np.nansum(c_hi * c_a) / c_a.sum()))
        outside = max(state_rng[0] - need[0], need[1] - state_rng[1], 0.0)
        layer_rows.append({"layer": lay, "statistic": stat, "cp3_low_k": need[0], "cp3_high_k": need[1], "state_low_k": state_rng[0], "state_high_k": state_rng[1], "outside_k": outside,
                           "cells_without_bracket": int(np.isnan(c_lo).sum())})
jwst_layers = pd.DataFrame(layer_rows)
jwst_layers.to_csv(TABLES / "jwst_layer_bracket.csv", index=False)
print(f"[comparators] Roman LISS sun side {published['lit_max']:.2f} K against {roman_bracket['lit_max']}, shade side {published['unlit_min']:.2f} K against {roman_bracket['unlit_min']}; JWST layer statistics outside the state's bracket by at most {jwst_layers.outside_k.max():.3f} K", flush=True)
fig, ax = plt.subplots(figsize=(9, 4.5))
for i, k in enumerate(tqdm(("lit_max", "unlit_min"), desc="bracket rows")):
    col = "bus_blanket_lit_max_k" if k == "lit_max" else "bus_blanket_unlit_min_k"
    ax.scatter(rc[col], np.full(len(rc), i) + np.linspace(-0.2, 0.2, len(rc)), s=12, color="#76b900", label="cases" if i == 0 else None)
    ax.plot(roman_bracket[k], [i, i], color="#3a3a3a", lw=6, alpha=0.4)
    ax.axvline(published[k], ymin=(i + 0.1) / 2, ymax=(i + 0.9) / 2, color="#d62728", lw=2, label="NASA LISS" if i == 0 else None)
ax.set_yticks([0, 1], ["hottest sunlit bus blanket node", "coldest unlit bus blanket node"])
ax.set_xlabel("K")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "roman_bracket.png", dpi=110)
(FIGURES / "roman_bracket.sidecar.json").write_text(json.dumps({"bracket_k": roman_bracket, "published_k": published, "cases": len(rc)}, indent=2))
print(f"[comparators] wrote {FIGURES / 'roman_bracket.png'}", flush=True)
plt.show()
display(jwst_layers)

# %% [markdown]
# ## 7. Gates
# Every acceptance line of the protocol with its measured value and tolerance, on the states as they will be written.

# %% [markdown]
# ### 7.1 Side Sources & Exemptions
# Give every side its source code from the reference solve and its exemption reason where no camera outside sees it, and measure the visible side area left without a temperature.

# %%
# Build each target's per-side codes and the exemption table, an unconverged body side carrying its ladder change in its bracket.
sampler.set_phase("gates")
SIDES, exempt_rows, widened_rows = {}, [], []
for (name, side_key), grp in tqdm(list(convergence[~convergence.converged].groupby(["target", "side"])), desc="unconverged sides"):
    body_name, side_name = side_key.rsplit(":", 1)
    s_i = 0 if side_name == "front" else 1
    tm_w = TARGETS[name]["model"]
    m = (TARGETS[name]["top"] == body_name) & (tm_w.role == ts.ROLE_SOLVED)
    widen = float(convergence[(convergence.target == name) & (convergence.side == side_key)].change_k.max())
    lo_w, hi_w = BRACKET[name]
    lo_w[m, s_i] -= widen
    hi_w[m, s_i] += widen
    widened_rows.append({"target": name, "side": side_key, "ladders": ", ".join(grp.ladder), "widened_k": widen, "area_m2": float(TARGETS[name]["area"][m].sum())})
widened = pd.DataFrame(widened_rows, columns=["target", "side", "ladders", "widened_k", "area_m2"])
widened.to_csv(TABLES / "widened_sides.csv", index=False)
print(f"[sides] unconverged body sides carried in their brackets: {widened.to_dict(orient='records')}", flush=True)
for name, tgt in tqdm(list(TARGETS.items()), desc="side codes"):
    tm, ref = tgt["model"], REF[name]
    net, flags = ref["net"], ref["flags"]
    nt = len(tm.tris)
    code = np.full((nt, 2), 6, dtype=np.int64)
    node_code = np.full(net.n_node, 6, dtype=np.int64)
    node_code[flags["leak"]] = 7
    node_code[flags["power"]] = 8
    node_code[flags["in_plane"]] = 9
    node_code[flags["floor"]] = 10
    node_code[flags["cavity"]] = 2
    cf, cb = net.face_values(node_code, fill=-1)
    code[:, 0], code[:, 1] = cf, cb
    solved = net.role == ts.ROLE_SOLVED
    bnd = net.role == ts.ROLE_BOUNDARY
    if name == "jwst":
        code[bnd] = 5
        code[mem] = 3
        code[core] = 4
    else:
        code[bnd] = 5
    # a solved side with no node is a closed solid's inner side or a sealed cavity's side; a sealed surface is exempt on both sides
    for s in (0, 1):
        dead = solved & (code[:, s] == -1)
        code[dead & tm.cavity[:, s], s] = 2
        code[dead & ~tm.cavity[:, s], s] = 0
    code[tm.enclosed] = 1
    temps = np.c_[ref["front"], ref["back"]]
    lo, hi = BRACKET[name]
    exempt = np.isin(code, st.EXEMPT_CODES)
    temps[exempt], lo[exempt], hi[exempt] = np.nan, np.nan, np.nan
    lo, hi = np.where(np.isfinite(lo), lo, np.nan), np.where(np.isfinite(hi), hi, np.nan)
    missing = ~exempt & ~(np.isfinite(temps) & np.isfinite(lo) & np.isfinite(hi))
    SIDES[name] = {"code": code, "temps": temps, "lo": lo, "hi": hi, "missing": missing}
    for c in st.EXEMPT_CODES:
        for s, side in ((0, "front"), (1, "back")):
            mk = code[:, s] == c
            for owner_p, area_p in pd.Series(tgt["area"][mk]).groupby(tm.owner[mk]).sum().items():
                exempt_rows.append({"target": name, "owner": owner_p, "side": side, "reason": st.SOURCE_CODES[c][0], "why": st.SOURCE_CODES[c][1], "area_m2": float(area_p)})
    print(f"[sides] {name}: visible side area without a temperature {float((tgt['area'][:, None] * missing).sum()):.6f} m2 over {int(missing.sum())} sides; exempt {float((tgt['area'][:, None] * exempt).sum()):.2f} m2; "
          f"codes {dict(zip(*np.unique(code, return_counts=True), strict=True))}", flush=True)
exempt_table = pd.DataFrame(exempt_rows)
exempt_table.to_csv(TABLES / "exempt_sides.csv", index=False)
display(exempt_table.groupby(["target", "reason"], as_index=False).agg(owners=("owner", "nunique"), area_m2=("area_m2", "sum")))

# %% [markdown]
# ### 7.2 Acceptance
# The identity, set-point, bookkeeping, convergence, coverage and comparison gates.

# %%
# Judge the run against the protocol.
rr = {name: [recip[(name, "rays", v)] for v in RAY_LADDER] for name in TARGETS}
gate_rows = [
    {"gate": f"JWST thermal-relevant roots whose geometry differs between {JWST_PRIOR_SCENE.parent.name} and {JWST_SCENE.parent.name}", "value": int((~identity.geometry_identical).sum()), "tolerance": 0},
    {"gate": "JWST CP3 membrane roots whose material binding differs between the releases", "value": int((~identity.binding_identical & identity.cp3_membrane_root).sum()), "tolerance": 0},
    {"gate": f"JWST CP3 patch count rebuilt on {JWST_SCENE.parent.name} minus the table", "value": abs(JS["cell_check"]["patches"] - JS["cell_check"]["table_patches"]), "tolerance": 0},
    {"gate": "JWST body triangle counts differing from the CP3 run of record", "value": int((~jwst_bodies.matches_record).sum()), "tolerance": 0},
    {"gate": "JWST CP3 layer statistics outside the state's bracket (K)", "value": float(jwst_layers.outside_k.max()), "tolerance": GATE_CP3_LAYER_K},
]
for name in tqdm(TARGETS, desc="target gates"):
    c = cases[cases.target == name]
    label = name.upper() if name == "jwst" else "Roman"
    gate_rows += [
        {"gate": f"{label} visible side area without a temperature (m2)", "value": float((TARGETS[name]["area"][:, None] * SIDES[name]["missing"]).sum()), "tolerance": 0.0},
        {"gate": f"{label} solar ray closure, largest over cases", "value": float(c.solar_ray_closure.abs().max()), "tolerance": GATE_CLOSURE},
        {"gate": f"{label} energy closure, largest over cases", "value": float(c.closure.abs().max()), "tolerance": GATE_CLOSURE},
        {"gate": f"{label} solve residual, largest over cases", "value": float(c.solve_residual.max()), "tolerance": KNOBS["solve_tol"]},
        {"gate": f"{label} per-unknown energy balance over its characteristic energy, largest over cases", "value": float(c.node_balance_max.max()), "tolerance": GATE_NODE_BALANCE},
        {"gate": f"{label} negative node solutions", "value": int(c.negative_nodes.max()), "tolerance": 0},
        {"gate": f"{label} solved side area whose body side is unconverged, carried in its bracket (fraction)", "value": float(widened[widened.target == name].area_m2.sum() / (2 * TARGETS[name]["area"][TARGETS[name]["model"].role == ts.ROLE_SOLVED].sum())), "tolerance": GATE_UNCONVERGED_AREA},
        {"gate": f"{label} reciprocity asymmetry ratio per fourfold ray increase", "value": float(rr[name][-1] / rr[name][-2]) if len(rr[name]) > 1 else float("inf"), "tolerance": GATE_RECIPROCITY_RATIO},
    ]
gate_rows.append({"gate": "Roman comparator body /World/Bus sides unconverged on either ladder", "value": int((~convergence[(convergence.target == "roman") & convergence.side.str.startswith("/World/Bus:")].converged).sum()), "tolerance": 0})
for k, label in tqdm((("lit_max", "published LISS sun side outside the hottest sunlit bus blanket bracket (K)"), ("unlit_min", "published LISS shade side outside the coldest unlit bus blanket bracket (K)")), desc="LISS gates"):
    lo_b, hi_b = roman_bracket[k]
    gate_rows.append({"gate": label, "value": float(max(lo_b - published[k], published[k] - hi_b, 0.0)), "tolerance": 0.0})
gates = pd.DataFrame(gate_rows)
gates["pass"] = gates.value <= gates.tolerance
gates.to_csv(TABLES / "gates.csv", index=False)
JWST_OK = bool(gates[gates.gate.str.startswith("JWST")]["pass"].all())
ROMAN_OK = bool(gates[~gates.gate.str.startswith("JWST")]["pass"].all())
print(f"[gates] passed {int(gates['pass'].sum())} of {len(gates)}; JWST {JWST_OK}, Roman {ROMAN_OK}; failed: {gates.loc[~gates['pass'], 'gate'].tolist()}", flush=True)
display(gates)

# %% [markdown]
# ## 8. States & LWIR Preview
# Write each target's v2 state when its gates pass, then image both through the inspector v3 LWIR cameras with the device view the observatory window runs.

# %% [markdown]
# ### 8.1 State Files
# Each state carries every side's reference temperature, low and high bracket, source code and owner prim beside the v1 fields.

# %%
# Write the state files.
sampler.set_phase("states")
written = {}
for name, ok in tqdm((("jwst", JWST_OK), ("roman", ROMAN_OK)), desc="states"):
    if not ok:
        print(f"[states] {name} not written: its gates did not all pass", flush=True)
        continue
    tgt, sd = TARGETS[name], SIDES[name]
    tm = tgt["model"]
    af, ab, ef, eb = tm.coat("reference", "reference")
    top_names = sorted(set(tgt["top"]))
    prims = sorted(set(tm.owner))
    prim_index = {p: i for i, p in enumerate(prims)}
    state = {"tris": tm.tris, "temperature_front_k": sd["temps"][:, 0], "temperature_back_k": sd["temps"][:, 1], "emittance_front": ef, "emittance_back": eb,
             "body": np.array([top_names.index(b) for b in tgt["top"]], dtype=np.int16), "temperature_front_low_k": sd["lo"][:, 0], "temperature_front_high_k": sd["hi"][:, 0],
             "temperature_back_low_k": sd["lo"][:, 1], "temperature_back_high_k": sd["hi"][:, 1], "source_front": sd["code"][:, 0], "source_back": sd["code"][:, 1], "prim": np.array([prim_index[o] for o in tm.owner], dtype=np.int32)}
    scene = JWST_SCENE if name == "jwst" else ROMAN_SCENE
    meta = {"target": "JWST" if name == "jwst" else "Roman", "release": str(scene), "release_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(), "bodies": top_names, "prims": prims,
            "binding_digests": {r: d["binding"] for r, d in (dig_now.items() if name == "jwst" else st.identity_digests(ROMAN_SCENE, sorted(set(tgt["top"]))).items())},
            "reference": {"coatings": "reference rows", "eps_star": LEAK["reference"], "set_points": "reference end", "power": "high end", "draw": "low end", "attitude": next(iter(tgt["sun"]))},
            "coating_cases": coating_cases[coating_cases["class"].isin(set(tm.material))].to_dict(orient="records"), "sources_manifest": sources_manifest[["document", "url", "sha256", "retrieved_at_utc"]].to_dict(orient="records"),
            "cases": cases[cases.target == name].drop(columns=["target"]).to_dict(orient="records"), "floor_k": FLOOR_K[name], "irradiance_w_m2": tgt["irradiance"],
            "meters_per_unit": 1.0, "front_side": "the side the triangle's winding normal points to",
            "model": "steady radiative equilibrium; conductive classes isothermal through thickness, blankets two-sided with a sourced leak to their body's interior, unreached sides merged in-plane, sourced radiator power and array draw"}
    if name == "jwst":
        meta.update({"thermal_record": str(CP3_ROOT.parent), "thermal_record_tables": {n: hashlib.sha256((CP3_ROOT / "outputs/tables" / n).read_bytes()).hexdigest() for n in ("reference_temperatures.parquet", "bracket.csv", "inputs.csv", "spot_inputs.csv", "bodies.csv")},
                     "identity": {"prior_release": str(JWST_PRIOR_SCENE), "geometry_identical": int(identity.geometry_identical.sum()), "binding_identical": int(identity.binding_identical.sum()), "roots": len(identity)},
                     "layer_scale": {str(k): v for k, v in JS["layer_scale"].items()}, "cp3_nearest_m": NEAREST_M})
    else:
        meta.update({"set_points": bounds, "interiors": interiors, "comparison": {"bracket_k": roman_bracket, "published_k": published}})
    written[name] = st.write_state(STATES / name, state, meta)
    print(f"[states] {name} written {STATES / name}: {written[name]['summary']}", flush=True)
display(pd.DataFrame([{"target": k, **{kk: vv for kk, vv in v["summary"].items() if not isinstance(vv, dict)}, "sha256": v["state_npz"]["sha256"][:16]} for k, v in written.items()]))

# %% [markdown]
# ### 8.2 LWIR Preview & Frame-Time Probe
# Load each written state back from its files, image it with the wide and zoom LWIR cameras from both sides at the preview standoff, and time a fixed run of frames with lag and noise carried between them.

# %%
# Image each state and time the device view.
sampler.set_phase("preview")
os.environ["DT_LWIR_MAX_BOUNCES"] = str(PREVIEW_MAX_BOUNCES)
cams = lv.configs(LWIR_SHEET)
print(f"[preview] specular paths followed to {PREVIEW_MAX_BOUNCES} bounces (DT_PREVIEW_MAX_BOUNCES)", flush=True)
print(f"[preview] cameras wide {cams['wide'].lens} f={cams['wide'].focal_length_m} m, zoom {cams['zoom'].lens} f={cams['zoom'].focal_length_m} m, {cams['wide'].width}x{cams['wide'].height}", flush=True)
jwst_sunward = -JSUN
preview_rows, images = [], {}
for target in tqdm(written, desc="preview targets"):
    s = st.load_state(STATES / target)["state"]
    centre = s["tris"].reshape(-1, 3).mean(axis=0)
    axis = jwst_sunward if target == "jwst" else u_ax
    for cam_name, cfg in cams.items():
        view = lv.LwirView(s, cfg)
        for side, sign in (("sun_side", 1.0), ("far_side", -1.0)):
            rng_m = cfg.focus_distance_m if cam_name == "zoom" else PREVIEW_RANGE_M[target]
            pos = centre + sign * axis * rng_m
            up = np.cross(axis, [1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.cross(axis, [0.0, 1.0, 0.0])
            view.sensor.reset()
            times = []
            for _ in range(PREVIEW_FRAMES):
                fr = view.frame(pos, centre - pos, up, rng_m)
                times.append(fr["elapsed_s"])
            h = view.host(fr)
            mem_used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
            row = {"target": target, "camera": cam_name, "view": side, "range_m": rng_m, "frames": PREVIEW_FRAMES, "max_bounces": view.knobs["max_bounces"], "frame_median_s": float(np.median(times[1:] or times)), "frame_p95_s": float(np.percentile(times[1:] or times, 95)),
                   "first_frame_s": times[0], "hit_pixels": h["hit_pixels"], "unknown_pixels": h["unknown_pixels"], "apparent_min_k": float(h["apparent_k"][h["first_face"] >= 0].min()) if h["hit_pixels"] else np.nan,
                   "apparent_max_k": float(h["apparent_k"].max()), "finite": bool(np.isfinite(h["apparent_k"]).all()), "clamped": h["clamped"], "device_memory_used_mib": mem_used, "triangles": view.triangles}
            preview_rows.append(row)
            images[(target, cam_name, side)] = h
            print(f"[preview] {target} {cam_name} {side} at {rng_m} m: median {row['frame_median_s'] * 1e3:.2f} ms p95 {row['frame_p95_s'] * 1e3:.2f} ms, hit {row['hit_pixels']}, unknown {row['unknown_pixels']}, apparent {row['apparent_min_k']:.1f}-{row['apparent_max_k']:.1f} K, device {mem_used} MiB", flush=True)
preview = pd.DataFrame(preview_rows)
preview.to_csv(TABLES / "preview.csv", index=False)
PREVIEW_UNKNOWN = int(preview.unknown_pixels.sum()) if len(preview) else -1
PREVIEW_OK = len(preview) == 8 and PREVIEW_UNKNOWN == 0 and bool(preview.finite.all())
print(f"[preview] {len(preview)} previews, unknown pixels {PREVIEW_UNKNOWN}, all finite {bool(preview.finite.all()) if len(preview) else False}; preview gate {PREVIEW_OK}", flush=True)
display(preview)

# %% [markdown]
# #### 8.2.1 Preview Figure
# Every camera's last frame at each target and side, in the window's own false colour.

# %%
# Draw the preview frames.
keys = list(images)
print(f"[preview figure] drawing {len(keys)} frames from {sorted({k[0] for k in keys})}", flush=True)
fig, axes = plt.subplots(max(1, len(keys) // 2), 2, figsize=(12, 3.2 * max(1, len(keys) // 2)), squeeze=False)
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
# #### 8.2.2 State Maps
# Each target's reference temperature and bracket width per triangle, seen along its sun axis from both sides.

# %%
# Draw both states from their sun axis.
print("[state figure] drawing reference temperature and bracket width of both states", flush=True)
fig, axes = plt.subplots(2, 4, figsize=(22, 10))
for r_i, (name, axis) in enumerate((("jwst", jwst_sunward), ("roman", u_ax))):
    if name not in written:
        continue
    s = st.load_state(STATES / name)["state"]
    e1, e2 = sla.null_space(axis[None])[:, 0], sla.null_space(axis[None])[:, 1]
    stride = max(1, len(s["tris"]) // 400000)
    c = s["tris"].mean(axis=1)[::stride]
    nrm = st.normals(s["tris"][::stride])
    for c_i, (view, label) in enumerate(((-axis, "sun side"), (axis, "far side"))):
        facing = nrm @ view < 0
        t = np.where(facing, s["temperature_front_k"][::stride], s["temperature_back_k"][::stride])
        w = np.where(facing, s["temperature_front_high_k"][::stride] - s["temperature_front_low_k"][::stride], s["temperature_back_high_k"][::stride] - s["temperature_back_low_k"][::stride])
        order = np.argsort(c @ -view)
        for k_i, (vals, cmap, unit) in enumerate(((t, "inferno", "K"), (w, "viridis", "bracket width K"))):
            ax = axes[r_i, 2 * c_i + k_i]
            known = np.isfinite(vals[order])
            ax.scatter((c @ e1)[order][~known], (c @ e2)[order][~known], s=0.2, color="#3a3a3a")
            sc = ax.scatter((c @ e1)[order][known], (c @ e2)[order][known], c=vals[order][known], s=0.2, cmap=cmap)
            ax.set_title(f"{name} {label}: {unit}", fontsize=9)
            ax.set_aspect("equal")
            plt.colorbar(sc, ax=ax)
fig.tight_layout()
fig.savefig(FIGURES / "states.png", dpi=100)
(FIGURES / "states.sidecar.json").write_text(json.dumps({k: v["summary"] for k, v in written.items()}, indent=2, default=float))
print(f"[state figure] wrote {FIGURES / 'states.png'}", flush=True)
plt.show()

# %% [markdown]
# ## 9. Staging & Summary
# Stage `surface_thermal_states` v3 from a green full run at a clean commit, then plot the compute and write the summary.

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
ALL_OK = JWST_OK and ROMAN_OK and PREVIEW_OK
if RUN_MODE != "full" or not ALL_OK or ATTEMPT["source"].get("dirty"):
    print(f"[staging] not staged: run_mode={RUN_MODE} jwst_ok={JWST_OK} roman_ok={ROMAN_OK} preview_ok={PREVIEW_OK} dirty={ATTEMPT['source'].get('dirty')}", flush=True)
else:
    if PACKAGE.exists():
        shutil.rmtree(PACKAGE)
    for target in tqdm(written, desc="staged targets"):
        shutil.copytree(STATES / target, PACKAGE / target)
    readme = [f"# Surface Thermal States {STATES_VERSION}", "", f"Per-face surface thermal states of {JWST_SCENE.parents[2].name} {JWST_SCENE.parent.name} and {ROMAN_SCENE.parents[2].name} {ROMAN_SCENE.parent.name} for the inspector LWIR cameras, built by attempt {ATTEMPT['attempt_id']} of surface_thermal_states_v2, with no visible side left without a temperature.", "",
              "- **Format:** each target folder holds `state.npz` (schema surface-thermal-state-v2: triangles in metres in the release's scene frame, front and back reference temperature in K, each side's low and high bracket, source code and owner prim index, front and back band emittance, body index) and `state.json` (its record, sha256, source codes, cases and sources).",
              "- **Exemptions:** a side is NaN only when its source code says no camera outside sees it: a closed solid's inner side, a surface sealed inside another solid, or a sealed cavity.",
              f"- **JWST:** the CP3 sunshield run of record 1c0ee1's membrane cells and core profile as fixed set points on {JWST_SCENE.parent.name}, every other body solved around them.",
              "- **Roman:** a steady radiative equilibrium of every class the release binds, its set points, leak, power and draw read from public documents; `state.json` carries every bracket case and the comparison with NASA's sun shade temperatures.",
              "- **Reading:** `dtlib.surface_thermal.load_state` refuses a state whose npz differs from its record and reads v1 and v2 states; `dtlib.lwir_view.LwirView` images it."]
    (PACKAGE / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    inputs = sorted({JWST_SCENE, JWST_PRIOR_SCENE, ROMAN_SCENE, LWIR_SHEET, FLIGHT_STATE_ROMAN, Path(roman_cfg["sources"]["technical_information"])} | set(publication.shared_dependencies(JWST_SCENE, SHARED_PREFIX)) | set(publication.shared_dependencies(ROMAN_SCENE, SHARED_PREFIX)))
    publication.write_reproduce(PACKAGE, repository="jwst-inspect/jwst_inspect", commit=commit,
                                entry_point=(f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {commit} && A=$(python tools/allocate_attempt.py --study {ATTEMPT['study']} --experiment {ATTEMPT['experiment']} | tail -1) && "
                                             "sbatch -p interactive --time=<hh:mm:ss> --gres=shard:<type>:<n> --cpus-per-task=8 --mem=<from the run's sacct MaxRSS> --export=ALL,DT_ATTEMPT_ROOT=$A sbatch/run_surface_thermal_states_v2.sbatch"),
                                environment=f"kernel jwst-dt from the shared Miniforge with the pins in environment/jwst-dt.requirements.lock at the commit; Python {platform.python_version()}; NVIDIA Warp {wp.__version__}",
                                run_record=str(SEALED_RECORD), inputs=inputs,
                                note=f"built by attempt {ATTEMPT['attempt_id']} (surface_thermal_states_v2), slurm job {os.environ.get('SLURM_JOB_ID')}; the JWST thermal record {CP3_ROOT.parent} and the sources records {', '.join(str(p.parent) for p in records.values())} are sealed records the run read, and the new documents it downloaded sit in the run record's outputs/raw with their sha256 in sources_manifest.csv and each state.json")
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
phase_cost = compute.groupby("phase", sort=False).agg(minutes=("minutes", lambda v: float(v.max() - v.min())), gpu_util_median=("gpu_util_pct", "median"), gpu_mem_peak_mib=("gpu_mem_mib", "max"), ram_peak_gib=("ram_used_gib", "max")).reset_index()
(FIGURES / "compute_usage.sidecar.json").write_text(phase_cost.to_json(orient="records", indent=2))
display(phase_cost)
ecc_end = subprocess.run(["nvidia-smi", f"--query-gpu={ECC_QUERY}", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
summary = {"gates_passed": int(gates["pass"].sum()), "gates": len(gates), "jwst_ok": JWST_OK, "roman_ok": ROMAN_OK, "preview_ok": PREVIEW_OK, "preview_unknown_pixels": PREVIEW_UNKNOWN, "states": {k: v["summary"] for k, v in written.items()},
           "roman_bracket_k": roman_bracket, "published_k": published, "convergence_max_k": convergence.groupby(["target", "ladder"]).change_k.max().to_dict(), "staged": str(staged) if staged else None,
           "ecc_start": ecc_start, "ecc_end": ecc_end, "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT)}
summary["convergence_max_k"] = {f"{a}:{b}": v for (a, b), v in summary["convergence_max_k"].items()}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"[surface_thermal_states_v2 done] gates={summary['gates_passed']}/{summary['gates']} jwst={JWST_OK} roman={ROMAN_OK} preview={PREVIEW_OK} staged={summary['staged']} ecc_end='{ecc_end}' elapsed={summary['elapsed_s']}s", flush=True)
plt.show()
