# %% [markdown]
# # 1. Sunshield Thermal Balance
# Solve the radiative balance of the five-layer JWST sunshield on the GPU with NVIDIA Warp mesh ray queries: sunlight and infrared traced through the scene's own membranes and the bodies around them, specular coatings from their sources, and one linear solve for every patch temperature, judged against NASA's published layer temperatures.
#
# ## Contents
# - [1. Sunshield Thermal Balance](#1-sunshield-thermal-balance)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Inputs](#3-inputs)
# - [4. Sunlight](#4-sunlight)
# - [5. Infrared Exchange](#5-infrared-exchange)
# - [6. Temperatures](#6-temperatures)
# - [7. Damage Hot Spot](#7-damage-hot-spot)
# - [8. Gaps, Gates & Summary](#8-gaps-gates--summary)
#
# **Goal:** build the healthy thermal model the damage hot and cold spots perturb, decide from sourced inputs alone whether it reproduces the published sunshield temperatures, and resolve the hot spot that sunlight through a perforation of layer 1 raises on layer 2.
# **Deliverables:** the sunlight budget, ray and patch convergence ladders, energy closure, temperature maps and radial profiles of every layer, the model bracket against the published 383, 221 and 36 K, the damage hot spot with its solver checks and bracket, a compute plot and a summary.
# **Acceptance:** exact ray and energy bookkeeping, converged temperatures, and each published value inside the model's bracket over the sourced input ranges; a hot-spot solver that matches its closed-form limit, closes energy and converges; every result is stated with its numbers whether or not it agrees.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
import ast  # matched fact values
import hashlib  # cache keys
import itertools  # input bracket
import json  # sidecars and the summary
import os  # documented knobs
import re  # statements read from downloaded pages
import subprocess  # device query
import sys  # interpreter version
import time  # elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # device arrays of the sparse exchange
import cupyx.scipy.sparse as css  # sparse exchange matrices on the device
import matplotlib.pyplot as plt  # maps, profiles and the bracket figure
import numpy as np  # host arrays
import pandas as pd  # tables
import psutil  # host resources
import warp as wp  # GPU ray queries
import yaml  # thermal model configuration
from IPython.display import display  # tables
from scipy.interpolate import griddata  # layer-to-layer gaps
from tqdm.auto import tqdm  # loop progress

from dtlib import damage_sources as ds  # fact numbers and page text
from dtlib import film_spot as fs  # the perforation hot spot: admitted-beam trace and film conduction
from dtlib import sph_film as sf  # Neish-Kibe equation 3 and its constants
from dtlib import telemetry  # background compute sampler
from dtlib import thermal_mc as tm  # the Monte Carlo radiative solver

wp.init()
print(f"[thermal imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} warp={wp.__version__} thermal_mc={tm.__file__}", flush=True)
print(f"[thermal imports] warp CUDA devices visible: {wp.get_cuda_device_count()}; damage_sources={ds.__file__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# The solver knobs come from `thermal_mc`; the ladders, the reference case and the gate knobs follow. The configuration maps the scene onto the solver and points every number at its source.

# %%
# Resolve the parameters and the output tree.
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
SOURCES_ATTEMPT = Path(os.environ["DT_DAMAGE_SOURCES_ATTEMPT"])  # catalog v10: the thermal values, the core region temperatures, the film conduction and the Sun's apparent diameter
IMPACT_ATTEMPT = Path(os.environ["DT_IMPACT_ENVIRONMENT_ATTEMPT"])  # impact_environment_v1 run whose median TM-4527 speed sets the projectile
CONFIG_PATH = Path(os.environ.get("DT_THERMAL_CONFIG", "config/thermal/sunshield_thermal_v1.yaml"))
KNOBS = tm.thermal_knobs(RUN_MODE)
SPOT = fs.spot_knobs(RUN_MODE)
CENTRE_S, EDGE_S = float(os.environ.get("DT_THERMAL_CENTRE_S", "0.15")), float(os.environ.get("DT_THERMAL_EDGE_S", "0.85"))  # normalised elliptical radius of the centre and edge zones
SPOT_REFINE_LADDER = [float(v) for v in os.environ.get("DT_SPOT_REFINE_LADDER", "0.5:1:2").split(":")]  # grid refinement over production: cell width and growth excess divided by each
SPOT_RAY_LADDER = [float(v) for v in os.environ.get("DT_SPOT_RAY_LADDER", "0.25:1:4").split(":")]  # rays over production
SPOT_MAP_HALF_M = float(os.environ.get("DT_SPOT_MAP_HALF_MM", "30")) * 1e-3  # half-width of the spot map window
SPOT_MAP_PIXELS = int(os.environ.get("DT_SPOT_MAP_PIXELS", "401"))
GATE_SPOT_ANALYTIC_FRAC = float(os.environ.get("DT_GATE_SPOT_ANALYTIC_FRAC", "0.01"))  # linear-limit solve against the closed-form disc, of its peak
GATE_SPOT_TRACE_CLOSURE = float(os.environ.get("DT_GATE_SPOT_TRACE_CLOSURE", "1e-9"))
GATE_SPOT_ENERGY_CLOSURE = float(os.environ.get("DT_GATE_SPOT_ENERGY_CLOSURE", "1e-6"))
GATE_SPOT_BOUNDARY_FRAC = float(os.environ.get("DT_GATE_SPOT_BOUNDARY_FRAC", "1e-3"))  # heat reaching the grid edge, of the absorbed power
GATE_SPOT_CONV_FRAC = float(os.environ.get("DT_GATE_SPOT_CONV_FRAC", "0.01"))  # peak change from production to the finer grid or the larger ray count
RAY_LADDER = [int(float(v)) for v in os.environ.get("DT_THERMAL_RAY_LADDER", "1024:4096:16384" if RUN_MODE == "full" else "128:256").split(":")]
PATCH_LADDER = [float(v) for v in os.environ.get("DT_THERMAL_PATCH_LADDER", "1.0:0.5:0.25:0.125:0.0625" if RUN_MODE == "full" else "1.5").split(":")]
GATE_RAY_CLOSURE = float(os.environ.get("DT_GATE_THERMAL_RAY_CLOSURE", "1e-9"))
GATE_ENERGY_CLOSURE = float(os.environ.get("DT_GATE_THERMAL_ENERGY_CLOSURE", "1e-9"))
GATE_SOLAR_FRAC = float(os.environ.get("DT_GATE_THERMAL_SOLAR_FRAC", "0.05"))  # intercepted sunlight against Menzel's sun-side power
GATE_EDGE_GAP_FRAC = float(os.environ.get("DT_GATE_THERMAL_EDGE_GAP_FRAC", "0.20"))  # scene edge gaps against NASA's 'around' value
GATE_RECIPROCITY_RATIO = float(os.environ.get("DT_GATE_THERMAL_RECIPROCITY_RATIO", "0.65"))  # asymmetry ratio over a fourfold ray increase; ray noise alone gives one half
GATE_RAY_CONV_K = float(os.environ.get("DT_GATE_THERMAL_RAY_CONV_K", "2.0"))
GATE_PATCH_CONV_K = float(os.environ.get("DT_GATE_THERMAL_PATCH_CONV_K", "5.0"))
CORE_BANDS = int(os.environ.get("DT_THERMAL_CORE_BANDS", "24" if RUN_MODE == "full" else "6"))  # bands of distance from the tower base over its length, plus one beyond it
CORE_BAND_LADDER = [int(v) for v in os.environ.get("DT_THERMAL_CORE_BAND_LADDER", "12:24" if RUN_MODE == "full" else "3:6").split(":")]  # the production count last
GATE_CORE_BAND_K = float(os.environ.get("DT_GATE_THERMAL_CORE_BAND_K", "2.0"))  # comparison temperatures between the two highest band counts
POLL_S = float(os.environ.get("DT_SOURCES_POLL_S", "5"))
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
TABLES, FIGURES, CACHE = OUTPUT_ROOT / "tables", OUTPUT_ROOT / "figures", ATTEMPT_ROOT / "checkpoints/thermal"
for folder in tqdm((TABLES, FIGURES, CACHE), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
cfg = yaml.safe_load(CONFIG_PATH.read_text())
CODE_SHA = hashlib.sha256(Path(tm.__file__).read_bytes()).hexdigest()
started = time.perf_counter()
np.random.seed(SEED)
print(f"[thermal params] run_mode={RUN_MODE} attempt={ATTEMPT_ROOT} sources={SOURCES_ATTEMPT.name} config={CONFIG_PATH} target={cfg['target']} code_sha={CODE_SHA[:12]}", flush=True)
print(f"[thermal params] knobs={KNOBS} ray ladder {RAY_LADDER} patch ladder {PATCH_LADDER} m", flush=True)
print(f"[thermal params] spot knobs={SPOT} refine ladder {SPOT_REFINE_LADDER} ray ladder {SPOT_RAY_LADDER}; impact environment {IMPACT_ATTEMPT.name}; centre zone s<{CENTRE_S}, edge zone s>{EDGE_S}", flush=True)
print(f"[thermal params] gates: ray closure {GATE_RAY_CLOSURE}, energy closure {GATE_ENERGY_CLOSURE}, solar {GATE_SOLAR_FRAC}, edge gap {GATE_EDGE_GAP_FRAC}, reciprocity ratio {GATE_RECIPROCITY_RATIO}, ray convergence {GATE_RAY_CONV_K} K, patch convergence {GATE_PATCH_CONV_K} K, core bands {CORE_BANDS} on ladder {CORE_BAND_LADDER} within {GATE_CORE_BAND_K} K", flush=True)

# %% [markdown]
# ### 2.3 Device & Compute Sampler
# Assert the scheduled GPU and start sampling CPU, memory, device, disk and network.

# %%
# Check the allocation and start the sampler.
device = wp.get_device("cuda:0")
smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
print(f"[thermal device] job={os.environ.get('SLURM_JOB_ID', 'absent')} device={device.name} sm_{device.arch} vram_gib={device.total_memory / 2**30:.1f} smi='{smi}'", flush=True)
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("inputs")
print(f"[thermal compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ## 3. Inputs
# Read every thermal value from its document, load the scene's membranes and the bodies around them, and check the scene's layer count and spacing against NASA's statements.

# %% [markdown]
# ### 3.1 Sourced Values
# The solar irradiance scaled to the mean JWST heliocentric distance, the coatings, the bus boundary and the published temperatures.

# %%
# Read the sourced values into one provenance table.
facts = pd.read_csv(SOURCES_ATTEMPT / "outputs/tables/facts.csv")
raw = SOURCES_ATTEMPT / "outputs/raw"


def fact(source, name):
    """Numeric values of one matched fact."""
    return [ds.number(v) for v in ast.literal_eval(facts[(facts.source_id == source) & (facts.fact == name)]["values"].iloc[0])]


def page(source):
    """Normalised text of a downloaded HTML source."""
    return ds.normalise(ds.html_text(raw / f"{source}.html"))


states = pd.read_csv(SOURCES_ATTEMPT / "outputs/tables/jwst_states.csv")
au_km = fact("nasa_earth_factsheet", "semimajor_axis_1e6km")[0] * 1e6
r_km = float(np.linalg.norm(states[["x_km", "y_km", "z_km"]].to_numpy(), axis=1).mean())
irradiance = fact("nasa_earth_factsheet", "solar_irradiance_wm2")[0] * (au_km / r_km) ** 2
coat = cfg["coatings"]
vda_row = pd.read_csv(SOURCES_ATTEMPT / f"outputs/tables/{coat['vda']['table']}.csv").set_index("item").loc[coat["vda"]["item"]]
vda_alpha, vda_eps = float(vda_row[coat["vda"]["alpha"]]), float(vda_row[coat["vda"]["emittance"]])
si_eps = fact("tfaws_2023", "layer1_view")[coat["si_emittance"]["index"]]
si_alpha = [fact("tfaws_2023", "si_al_kapton_alpha_over_e")[0] * si_eps, 1.0 - fact("tfaws_2023", "layer1_solar_reflectance_pct")[0] / 100.0]
bus_cfg = cfg["boundaries"][0]
bus_k = fact("tfaws_2023", "bus_k")
bus_eps = [float(vda_row[bus_cfg["emittance"]["low"]["field"]]), float(bus_cfg["emittance"]["high"]["value"])]
cold_cfg = cfg["boundaries"][1]
cold_k = [fact(cold_cfg["temperature_k"][end]["source"], cold_cfg["temperature_k"][end]["fact"])[cold_cfg["temperature_k"][end]["index"]] for end in ("low", "high")]
core_cfg = cfg["core_profile"]
top_k = fact(core_cfg["top"]["source"], core_cfg["top"]["fact"])
core_eps = [fact(core_cfg["emittance"]["low"]["source"], core_cfg["emittance"]["low"]["fact"])[core_cfg["emittance"]["low"]["index"]], float(core_cfg["emittance"]["high"]["value"])]
core_warm_end = fact(core_cfg["check"]["source"], core_cfg["check"]["fact"])[0]
cold_eps = [float(vda_row[cold_cfg["emittance"]["low"]["field"]]), float(cold_cfg["emittance"]["high"]["value"])]
n_layers = int(re.search(cfg["layers"]["count"]["raw_pattern"], page("nasa_sunshield")).group(1))
words = {"one": 1, "two": 2, "three": 3}
gap_text = re.search(cfg["layers"]["spacing"]["raw_pattern"], page("nasa_webb_sunshield_page")).groups()
INCH = 0.0254  # metres per inch, a unit definition
centre_gap_in, edge_gap_in = [1.0, float(words[gap_text[1]])], float(gap_text[2])
published = {"L1_max": fact("nasa_sunshield", "layer1_max_k")[0], "L5_max": fact("nasa_sunshield", "layer5_k")[0], "L5_min": fact("nasa_sunshield", "layer5_k")[1]}
sunside_max = fact("menzel_2023", "sunside_max_k")[0]
solar_power = fact("menzel_2023", "solar_power_w")[0]
delta_15 = fact("tfaws_2023", "layer15_delta_c")[0]
si_layers = [i - 1 for i in coat["sun_si_layers"]]
eps_sun = [si_eps if i in si_layers else vda_eps for i in range(n_layers)]
eps_space = [vda_eps] * n_layers
inputs = pd.DataFrame([
    {"value": "solar irradiance at JWST (W/m2)", "number": irradiance, "source": f"NASA Earth fact sheet {fact('nasa_earth_factsheet', 'solar_irradiance_wm2')[0]} W/m2 at 1 AU, mean Horizons distance {r_km / au_km:.4f} AU"},
    {"value": "layers", "number": n_layers, "source": "NASA Webb's Sunshield page"},
    {"value": "centre gap (in)", "number": centre_gap_in, "source": "NASA Webb sunshield page: an inch or two"},
    {"value": "edge gap (in)", "number": edge_gap_in, "source": "NASA Webb sunshield page: around"},
    {"value": "Si side emittance", "number": si_eps, "source": "TFAWS 2023, layer 1 e"},
    {"value": "Si side absorptance bracket", "number": si_alpha, "source": "TFAWS 2023: alpha/e ratio times e, and one minus the 50 percent solar reflectance"},
    {"value": "VDA absorptance, emittance", "number": [vda_alpha, vda_eps], "source": "Henninger 1984, vapor-deposited aluminum"},
    {"value": "bus temperature (K)", "number": bus_k, "source": "TFAWS 2023, spacecraft bus element"},
    {"value": "bus emittance bound", "number": bus_eps, "source": "VDA low bound, black body high bound; no source states it"},
    {"value": "telescope-side temperature bound (K)", "number": cold_k, "source": "OTIS 2019 flight-like goals: secondary mirror low end, primary mirror high end"},
    {"value": "core profile telescope end (K)", "number": top_k, "source": "OTIS 2019 primary mirror goals"},
    {"value": "core profile emittance bound", "number": core_eps, "source": "Sheldahl 100XC black Kapton minimum, black body high bound"},
    {"value": "core warm end (K)", "number": core_warm_end, "source": "Core 2 2016: the core carries this down to the telescope"},
    {"value": "telescope-side emittance bound", "number": cold_eps, "source": "VDA low bound, black body high bound; no source states it"},
    {"value": "published layer temperatures (K)", "number": list(published.values()), "source": "NASA Webb's Sunshield page: layer 1 max, layer 5 max and min"},
    {"value": "sun-side ceiling (K)", "number": sunside_max, "source": "Menzel 2023"},
    {"value": "sun-side solar power (W)", "number": solar_power, "source": "Menzel 2023"},
    {"value": "layer 1 to 5 difference (C)", "number": delta_15, "source": "TFAWS 2023"}])
inputs.to_csv(TABLES / "inputs.csv", index=False)
print(f"[thermal inputs] irradiance {irradiance:.1f} W/m2 at {r_km / au_km:.4f} AU; {n_layers} layers, gaps {centre_gap_in} in to {edge_gap_in} in; Si eps {si_eps} alpha {si_alpha}; VDA {vda_alpha}/{vda_eps}; bus {bus_k} K eps {bus_eps}; telescope side {cold_k} K eps {cold_eps}; core profile to {top_k} K, eps {core_eps}, core warm end {core_warm_end} K; published {published}", flush=True)
display(inputs)

# %% [markdown]
# ### 3.2 Scene Membranes & Spacing
# Load the five membranes the configuration names, check them against the stated layer count, and measure each layer's gap above the one before it at the centre and the edge.

# %%
# Load the membranes and measure their gaps.
scene = cfg["scene"]["path"]
print(f"[thermal scene] loading {len(cfg['membranes']['prims'])} membranes from {scene}; coated copies left out: {cfg['membranes']['coated_copies']}", flush=True)
membranes = tm.load_meshes(scene, cfg["membranes"]["prims"])
frame0 = tm.stack_frame(membranes[0][0])
c0, e1, e2, nrm = frame0
half = np.abs(np.c_[(membranes[0][0] - c0) @ e1, (membranes[0][0] - c0) @ e2]).max(axis=0)
gap_rows, profiles = [], []
for i in tqdm(range(1, len(membranes)), desc="layer gaps"):
    pa, pb = membranes[i - 1][0], membranes[i][0]
    uva, uvb = np.c_[(pa - c0) @ e1, (pa - c0) @ e2], np.c_[(pb - c0) @ e1, (pb - c0) @ e2]
    gap = (pb - c0) @ nrm - griddata(uva, (pa - c0) @ nrm, uvb, method="linear")
    s = np.hypot(uvb[:, 0] / half[0], uvb[:, 1] / half[1])
    ok = ~np.isnan(gap)
    centre, edge = ok & (s < CENTRE_S), ok & (s > EDGE_S)
    gap_rows.append({"pair": f"{i}-{i + 1}", "centre_median_in": float(np.median(gap[centre]) / INCH), "edge_median_in": float(np.median(gap[edge]) / INCH), "negative_points": int((gap[ok] < 0).sum())})
    profiles.append((s[ok], gap[ok] / INCH))
gaps_scene = pd.DataFrame(gap_rows)
areas = [float(tm.tri_geometry(p, t)[0].sum()) for p, t in membranes]
gaps_scene.to_csv(TABLES / "scene_gaps.csv", index=False)
print(f"[thermal scene] {len(membranes)} membranes, areas {np.round(areas, 1).tolist()} m2; gaps {gaps_scene.round(2).to_dict(orient='records')}", flush=True)
display(gaps_scene.round(3))

# %% [markdown]
# #### 3.2.1 Gap Profiles
# Plot each layer's gap above the one before it against the normalised elliptical radius, with NASA's centre and edge statements.

# %%
# Draw the gap profiles.
print(f"[thermal scene] drawing the gap profiles of {len(profiles)} layer pairs against NASA's centre {centre_gap_in} in and edge {edge_gap_in} in", flush=True)
fig, ax = plt.subplots(figsize=(8, 4.5))
bins = np.linspace(0, 1, 21)
for (s, g), row in zip(profiles, gap_rows, strict=True):
    idx = np.digitize(s, bins)
    med = [np.median(g[idx == k]) if np.any(idx == k) else np.nan for k in range(1, len(bins))]
    ax.plot(0.5 * (bins[1:] + bins[:-1]), med, marker="o", ms=3, label=f"layers {row['pair']}")
ax.axhspan(*centre_gap_in, xmax=0.15, color="#76b900", alpha=0.25, label="NASA centre, an inch or two")
ax.axhline(edge_gap_in, xmin=0.85, color="#76b900", lw=3, label="NASA edge, around")
ax.set_xlabel("normalised elliptical radius")
ax.set_ylabel("gap in")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES / "scene_gaps.png", dpi=110)
(FIGURES / "scene_gaps.sidecar.json").write_text(json.dumps({"scene": scene, "gaps": gap_rows, "nasa_centre_in": centre_gap_in, "nasa_edge_in": edge_gap_in}, indent=2))
print(f"[thermal scene] wrote {FIGURES / 'scene_gaps.png'}", flush=True)
plt.show()

# %% [markdown]
# ### 3.3 Surrounding Bodies
# Load the bus and the telescope side as fixed-temperature boundaries, cut the deployed tower and the telescope-side blankets into bands of distance from the tower base for the sourced core profile, keep the rest as solar occluders, and list what each covers.

# %%
# Load the boundary, core-profile and occluder bodies.


def merged(prims):
    """One body from the meshes under several root prims."""
    parts = tm.load_meshes(scene, prims)
    offs = np.cumsum([0] + [len(p) for p, _ in parts[:-1]])
    return np.concatenate([p for p, _ in parts]), np.concatenate([t + o for (_, t), o in zip(parts, offs, strict=True)])


def compact(points, tris):
    """A body holding only the vertices its triangles use."""
    used, inverse = np.unique(tris, return_inverse=True)
    return points[used], inverse.reshape(tris.shape)


bus_body, cold_body = merged(bus_cfg["prims"]), merged(cold_cfg["prims"])
core_prims = [b["prim"] for b in core_cfg["bodies"]]
occluder_names = [p for p in cfg["occluders"]["prims"] if p not in core_prims]
occluders = tm.load_meshes(scene, occluder_names)
# the tower axis is its principal direction; its base is the end nearer the bus
tower_body = merged([core_cfg["axis_body"]])
t_centre = tower_body[0].mean(axis=0)
t_axis = np.linalg.svd(tower_body[0] - t_centre, full_matrices=False)[2][0]
t_coord = (tower_body[0] - t_centre) @ t_axis
bus_coord = float((bus_body[0].mean(axis=0) - t_centre) @ t_axis)
if abs(bus_coord - t_coord.min()) > abs(bus_coord - t_coord.max()):
    t_axis, t_coord = -t_axis, -t_coord
t_base, t_length = t_centre + t_coord.min() * t_axis, float(np.ptp(t_coord))
h_last = float(np.median((membranes[-1][0] - c0) @ nrm))
core_parts = []
for b in tqdm(core_cfg["bodies"], desc='sunshield_thermal_v1: Load the boundary, core-profile and oc', leave=False):
    p, t = tower_body if b["prim"] == core_cfg["axis_body"] else merged([b["prim"]])
    cen = p[t].mean(axis=1)
    if b["side"] == "telescope":
        tel = (cen - c0) @ nrm > h_last
        occluders.append(compact(p, t[~tel]))
        occluder_names.append(f"{b['prim']} (sun side of layer {n_layers})")
        t, cen = t[tel], cen[tel]
    dist = (cen - t_base) @ t_axis if b["distance"] == "axial" else np.linalg.norm(cen - t_base, axis=1)
    core_parts.append((p, t, dist))


def core_bands(n_bands):
    """Core bodies cut into bands of distance from the tower base, with the distance each band's temperature is read at."""
    edges = np.r_[np.linspace(0.0, t_length, n_bands + 1), np.inf]
    out, mids = [], []
    for k in range(len(edges) - 1):
        sel = [compact(p, t[(d >= edges[k]) & (d < edges[k + 1])]) for p, t, d in core_parts if ((d >= edges[k]) & (d < edges[k + 1])).any()]
        if sel:
            offs = np.cumsum([0] + [len(p) for p, _ in sel[:-1]])
            out.append((np.concatenate([p for p, _ in sel]), np.concatenate([t + o for (_, t), o in zip(sel, offs, strict=True)])))
            mids.append(min(0.5 * (edges[k] + edges[k + 1]), t_length))
    return out, np.asarray(mids)


def band_temps(mids, base_k, end_k):
    """Band temperatures linear in distance from the tower base over its length, the telescope value beyond."""
    return list(base_k + (end_k - base_k) * np.clip(mids / t_length, 0.0, 1.0))


core_bodies, core_mids = core_bands(CORE_BANDS)
bodies = pd.DataFrame([{"body": ", ".join(bus_cfg["prims"]), "role": "boundary at the bus temperature", "triangles": len(bus_body[1]), "area_m2": float(tm.tri_geometry(*bus_body)[0].sum())},
                       {"body": ", ".join(cold_cfg["prims"]), "role": "boundary at the telescope-side temperature", "triangles": len(cold_body[1]), "area_m2": float(tm.tri_geometry(*cold_body)[0].sum())}]
                      + [{"body": f"core band {k + 1} at {m:.2f} m from the tower base", "role": "boundary on the core profile", "triangles": len(t), "area_m2": float(tm.tri_geometry(p, t)[0].sum())} for k, ((p, t), m) in enumerate(zip(core_bodies, core_mids, strict=True))]
                      + [{"body": name, "role": "solar occluder", "triangles": len(t), "area_m2": float(tm.tri_geometry(p, t)[0].sum())} for name, (p, t) in zip(occluder_names, occluders, strict=True)])
bodies.to_csv(TABLES / "bodies.csv", index=False)
print(f"[thermal bodies] bus {len(bus_body[1])} triangles, telescope side {len(cold_body[1])} triangles; tower length {t_length:.2f} m with its base {(t_base - c0) @ nrm:.2f} m along the stack normal; {len(core_bodies)} core bands, {sum(len(t) for _, t in core_bodies)} triangles; {len(occluders)} occluders", flush=True)
display(bodies.round(2))

# %% [markdown]
# ## 4. Sunlight
# Trace a uniform beam along the stack normal, the full-illumination bound, through the shield and the bodies; every ray ends absorbed, escaped or unresolved, so the beam must close.

# %% [markdown]
# ### 4.1 Solar Pass
# Build the as-built stack at the production patch size and record where the sunlight goes for each Si absorptance.

# %%
# Trace the sunlight.
sampler.set_phase("sunlight")


def build(patch_m, n_bands=CORE_BANDS):
    """The as-built stack with the bus, telescope-side and core-profile boundaries and the occluders at one patch edge; returns the stack, its frame and the band distances."""
    bands, mids = (core_bodies, core_mids) if n_bands == CORE_BANDS else core_bands(n_bands)
    return tm.Stack(membranes, frame0, patch_m, boundaries=[bus_body, cold_body, *bands], occluders=occluders), frame0, mids


t0 = time.perf_counter()
stack, frame, mids_prod = build(KNOBS["patch_m"])
print(f"[thermal sunlight] stack of {stack.n_patch} patches and {len(stack.slot)} triangles built in {time.perf_counter() - t0:.1f} s; tracing {KNOBS['solar_rays']} rays per absorptance", flush=True)
solar, budget_rows = {}, []
for a in tqdm(si_alpha, desc="solar absorptance"):
    alpha_sun = [a if i in si_layers else vda_alpha for i in range(n_layers)]
    q, info = stack.solar(frame[3], irradiance, alpha_sun, [vda_alpha] * n_layers, KNOBS)
    solar[a] = q
    budget_rows.append({"alpha_si": a, "beam_kw": info["beam_w"] / 1e3, "intercepted_kw": info["intercepted_w"] / 1e3, "layers_kw": info["layers_w"] / 1e3, "bus_kw": info["boundaries_w"][0] / 1e3, "telescope_side_kw": info["boundaries_w"][1] / 1e3,
                        "core_kw": float(sum(info["boundaries_w"][2:])) / 1e3,
                        "occluders_kw": info["occluders_w"] / 1e3, "escaped_kw": info["escaped_w"] / 1e3, "unresolved_kw": info["unresolved_w"] / 1e3, "ray_closure": info["ray_closure"],
                        **{f"layer{i + 1}_kw": float(q[stack.patch_layer == i].sum()) / 1e3 for i in range(n_layers)}})
    print(f"[thermal sunlight] alpha {a:.3f}: intercepted {info['intercepted_w'] / 1e3:.1f} kW of a {info['beam_w'] / 1e3:.1f} kW beam; layers {info['layers_w'] / 1e3:.2f} kW, bus {info['boundaries_w'][0] / 1e3:.2f} kW, occluders {info['occluders_w'] / 1e3:.2f} kW, ray closure {info['ray_closure']:+.1e}", flush=True)
budget = pd.DataFrame(budget_rows)
budget.to_csv(TABLES / "solar_budget.csv", index=False)
display(budget.round(4))

# %% [markdown]
# ### 4.2 Direct Sun On Layer 1
# Map the sunlight layer 1 absorbs, with the shadows the bus, blankets and solar array cast at this attitude.

# %%
# Draw the absorbed-sunlight map of layer 1.
print(f"[thermal sunlight] drawing the layer 1 absorbed-sunlight map at Si alpha {si_alpha[-1]:.3f}", flush=True)
uv = np.c_[(stack.patch_centre - frame[0]) @ frame[1], (stack.patch_centre - frame[0]) @ frame[2]]
l1 = stack.patch_layer == 0
flux = solar[si_alpha[-1]] / stack.patch_area
fig, ax = plt.subplots(figsize=(10, 6.5))
sc = ax.scatter(uv[l1, 0], uv[l1, 1], c=flux[l1], s=9 * (KNOBS["patch_m"] / 0.5) ** 2, marker="s", cmap="inferno")
fig.colorbar(sc, ax=ax, label=f"absorbed sunlight W/m2, Si alpha {si_alpha[-1]:.2f}")
ax.set_aspect("equal")
ax.set_xlabel("long axis m")
ax.set_ylabel("short axis m")
ax.set_title(f"layer 1 absorbed sunlight, beam along the stack normal, {irradiance:.0f} W/m2")
fig.tight_layout()
fig.savefig(FIGURES / "layer1_sunlight.png", dpi=110)
(FIGURES / "layer1_sunlight.sidecar.json").write_text(json.dumps({"alpha_si": si_alpha[-1], "irradiance_wm2": irradiance, "patch_m": KNOBS["patch_m"], "budget": budget_rows[-1]}, indent=2))
print(f"[thermal sunlight] layer 1 flux {flux[l1].min():.0f} to {flux[l1].max():.0f} W/m2; shadowed patches {int((flux[l1] < 0.05 * flux[l1].max()).sum())} of {int(l1.sum())}; wrote {FIGURES / 'layer1_sunlight.png'}", flush=True)
plt.show()

# %% [markdown]
# ## 5. Infrared Exchange
# Trace cosine-weighted infrared rays from both faces of every patch (the boundaries' coupling follows by reciprocity), settle the ray count and the patch size on ladders, then compute the exchange for every combination of boundary emittances.

# %% [markdown]
# ### 5.1 Ray Ladder
# Raise the rays per face fourfold at a time on the as-built stack with the hottest inputs; the reciprocity asymmetry should halve with each step if it is ray noise, and the extreme temperatures should settle.


# %%
# Run the ray ladder.
sampler.set_phase("ray ladder")


def key(*parts):
    """Cache key over the inputs that change a result."""
    blob = json.dumps([CODE_SHA, scene, SEED, cfg, *parts], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def extremes(temp, st):
    """The three published comparison temperatures of one solve."""
    l1, l5 = temp[st.patch_layer == 0], temp[st.patch_layer == n_layers - 1]
    return {"L1_max": float(l1.max()), "L5_max": float(l5.max()), "L5_min": float(l5.min())}


def ladder_point(st, frame, mids, label, knobs):
    """One converged-or-not solve with the hottest inputs, cached by key."""
    path = CACHE / f"ladder_{key(label, knobs, st.n_patch, len(mids))[:16]}.json"
    if path.exists():
        rec = json.loads(path.read_text())
        print(f"[thermal cache] hit {path.name} ({label}); saved {rec['elapsed_s']:.0f} s", flush=True)
        return rec
    t0 = time.perf_counter()
    alpha_sun = [si_alpha[-1] if i in si_layers else vda_alpha for i in range(n_layers)]
    q, _ = st.solar(frame[3], irradiance, alpha_sun, [vda_alpha] * n_layers, knobs)
    frac, info = st.exchange(eps_sun, eps_space, [bus_eps[-1], cold_eps[-1], *[core_eps[-1]] * len(mids)], knobs, log=lambda m: print(f"[thermal exchange] {label}: {m}", flush=True))
    temp, bal = st.solve(q, frac, eps_sun, eps_space, [bus_k[-1], cold_k[-1], *band_temps(mids, bus_k[-1], top_k[-1])])
    rec = {"label": label, "patches": st.n_patch, "bands": len(mids), "ir_rays": knobs["ir_rays"], "patch_m": knobs["patch_m"], "reciprocity": st.reciprocity(frac, eps_sun, eps_space), "ray_closure": info["ray_closure"],
           "energy_closure": bal["closure"], "elapsed_s": time.perf_counter() - t0, **extremes(temp, st)}
    path.write_text(json.dumps(rec))
    print(f"[thermal cache] miss, wrote {path.name} ({label})", flush=True)
    return rec


ray_rows = []
for rays in tqdm(RAY_LADDER, desc="ray ladder"):
    knobs = {**KNOBS, "ir_rays": rays}
    rec = ladder_point(stack, frame, mids_prod, f"rays {rays}", knobs)
    ray_rows.append(rec)
    print(f"[thermal ray ladder] {rays} rays per face: reciprocity {rec['reciprocity']:.4f}, L1 max {rec['L1_max']:.1f} K, L5 max {rec['L5_max']:.1f} K, L5 min {rec['L5_min']:.1f} K, {rec['elapsed_s']:.0f} s", flush=True)
ray_ladder = pd.DataFrame(ray_rows)
ray_ladder.to_csv(TABLES / "ray_ladder.csv", index=False)
display(ray_ladder.round(4))

# %% [markdown]
# ### 5.2 Patch Ladder
# Refine the patch edge at the production ray count; the maxima sharpen as hot regions are resolved, so the change between the two finest patches bounds the resolution error.

# %%
# Run the patch ladder.
sampler.set_phase("patch ladder")
patch_rows = []
for pm_ in tqdm(PATCH_LADDER, desc="patch ladder"):
    st_p, fr_p, mids_p = (stack, frame, mids_prod) if pm_ == KNOBS["patch_m"] else build(pm_)
    rec = ladder_point(st_p, fr_p, mids_p, f"patch {pm_}", {**KNOBS, "patch_m": pm_})
    patch_rows.append(rec)
    print(f"[thermal patch ladder] {pm_} m, {rec['patches']} patches: L1 max {rec['L1_max']:.1f} K, L5 max {rec['L5_max']:.1f} K, L5 min {rec['L5_min']:.1f} K, reciprocity {rec['reciprocity']:.4f}, {rec['elapsed_s']:.0f} s", flush=True)
    if st_p is not stack:
        del st_p
patch_ladder = pd.DataFrame(patch_rows)
patch_ladder.to_csv(TABLES / "patch_ladder.csv", index=False)
display(patch_ladder.round(4))

# %% [markdown]
# #### 5.2.1 Convergence Figure
# Plot the three comparison temperatures and the reciprocity asymmetry along both ladders.

# %%
# Draw the convergence figure.
print(f"[thermal convergence] drawing {len(ray_ladder)} ray-ladder and {len(patch_ladder)} patch-ladder points", flush=True)
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for col, color in (("L1_max", "#e0533d"), ("L5_max", "#76b900"), ("L5_min", "#3a7bd5")):
    axes[0].plot(ray_ladder.ir_rays, ray_ladder[col], marker="o", color=color, label=col)
    axes[1].plot(patch_ladder.patch_m, patch_ladder[col], marker="o", color=color, label=col)
axes[0].set_xscale("log", base=2)
axes[0].set_xlabel("infrared rays per face")
axes[1].invert_xaxis()
axes[1].set_xlabel("patch edge m")
for axis in axes[:2]:
    axis.set_ylabel("K")
    axis.legend(fontsize=8)
axes[2].loglog(ray_ladder.ir_rays, ray_ladder.reciprocity, marker="o", color="#76b900", label="measured")
axes[2].loglog(ray_ladder.ir_rays, ray_ladder.reciprocity.iloc[0] * np.sqrt(ray_ladder.ir_rays.iloc[0] / ray_ladder.ir_rays), ls="--", color="#3a3a3a", label="ray noise, one over root N")
axes[2].set_xlabel("infrared rays per face")
axes[2].set_ylabel("reciprocity asymmetry")
axes[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES / "convergence.png", dpi=110)
(FIGURES / "convergence.sidecar.json").write_text(json.dumps({"ray_ladder": ray_rows, "patch_ladder": patch_rows}, indent=2, default=float))
print(f"[thermal convergence] wrote {FIGURES / 'convergence.png'}", flush=True)
plt.show()

# %% [markdown]
# ### 5.3 Core Band Ladder
# Cut the core profile into more bands at the production patch and ray count; the comparison temperatures should settle as the band temperatures approach the continuous profile.

# %%
# Run the core band ladder.
sampler.set_phase("band ladder")
band_rows = []
for nb_ in tqdm(CORE_BAND_LADDER, desc="core band ladder"):
    st_b, fr_b, mids_b = (stack, frame, mids_prod) if nb_ == CORE_BANDS else build(KNOBS["patch_m"], nb_)
    rec = ladder_point(st_b, fr_b, mids_b, f"bands {nb_}", KNOBS)
    band_rows.append(rec)
    print(f"[thermal band ladder] {nb_} bands ({len(mids_b)} with triangles): L1 max {rec['L1_max']:.1f} K, L5 max {rec['L5_max']:.1f} K, L5 min {rec['L5_min']:.1f} K, {rec['elapsed_s']:.0f} s", flush=True)
    if st_b is not stack:
        del st_b
band_ladder = pd.DataFrame(band_rows)
band_ladder.to_csv(TABLES / "band_ladder.csv", index=False)
display(band_ladder.round(4))

# %% [markdown]
# ### 5.4 Production Exchanges
# Compute the exchange for each combination of bus, telescope-side and core-profile emittance bounds at the production knobs, as sparse matrices reduced on the device and cached by input hash.

# %%
# Compute the production exchanges.
sampler.set_phase("exchange")
production = {}
for eb, ec, ek in tqdm(list(itertools.product(bus_eps, cold_eps, core_eps)), desc="boundary emittances"):
    case = f"bus eps {eb}, telescope side eps {ec}, core eps {ek}"
    path = CACHE / f"exchange_{key(eb, ec, ek, len(mids_prod), KNOBS)[:16]}.npz"
    t0 = time.perf_counter()
    if path.exists():
        z = np.load(path)
        frac = css.csr_matrix((cp.asarray(z["data"]), (cp.asarray(z["row"]), cp.asarray(z["col"]))), shape=tuple(int(v) for v in z["shape"]))
        info = json.loads(str(z["info"]))
        print(f"[thermal cache] hit {path.name} ({case})", flush=True)
    else:
        frac, info = stack.exchange(eps_sun, eps_space, [eb, ec, *[ek] * len(mids_prod)], KNOBS, log=lambda m, c=case: print(f"[thermal exchange] {c}: {m}", flush=True))
        coo = frac.tocoo()
        np.savez(path, row=cp.asnumpy(coo.row), col=cp.asnumpy(coo.col), data=cp.asnumpy(coo.data), shape=np.array(frac.shape), info=json.dumps(info))
        print(f"[thermal cache] miss, wrote {path.name} ({case}, {path.stat().st_size / 2**20:.0f} MiB)", flush=True)
    info["reciprocity"] = stack.reciprocity(frac, eps_sun, eps_space)
    production[(eb, ec, ek)] = (frac, info)
    print(f"[thermal exchange] {case}: {stack.n_patch} patches, {info['nnz']} non-zero couplings, escaped {info['escaped_frac']:.3f}, unresolved max {info['unresolved_frac']:.1e}, ray closure {info['ray_closure']:.1e}, reciprocity {info['reciprocity']:.4f}, {time.perf_counter() - t0:.0f} s", flush=True)

# %% [markdown]
# ## 6. Temperatures
# Solve every combination of the sourced input ranges, map the reference case and compare the bracket with the published values.

# %% [markdown]
# ### 6.1 Bracket
# Solve Si absorptance, bus temperature and emittance, telescope-side temperature and emittance, and the core profile's telescope end and emittance in every combination; the published values must fall inside the spread.

# %%
# Solve the bracket.
sampler.set_phase("temperatures")
rows, temps = [], {}
for (eb, ec, ek), (frac, _info) in tqdm(production.items(), desc="bracket"):
    for a, tb, tc, tt in itertools.product(si_alpha, bus_k, cold_k, top_k):
        temp, bal = stack.solve(solar[a], frac, eps_sun, eps_space, [tb, tc, *band_temps(mids_prod, tb, tt)])
        temps[(eb, ec, ek, a, tb, tc, tt)] = temp
        row = {"bus_eps": eb, "cold_eps": ec, "core_eps": ek, "alpha_si": a, "bus_k": tb, "cold_k": tc, "top_k": tt, "energy_closure": bal["closure"], "negative_patches": bal["negative_patches"], "solve_residual": bal["solve_residual"],
               "solar_kw": bal["solar_absorbed_w"] / 1e3, "from_bodies_kw": bal["from_bodies_w"] / 1e3, "to_bodies_kw": bal["to_bodies_w"] / 1e3, "to_space_kw": bal["to_space_w"] / 1e3, **extremes(temp, stack),
               "shaded_max": float(temp[stack.patch_layer > 0].max())}
        for li in range(n_layers):
            tl, wl = temp[stack.patch_layer == li], stack.patch_area[stack.patch_layer == li]
            row[f"L{li + 1}_mean"] = float((tl * wl).sum() / wl.sum())
        rows.append(row)
        print(f"[thermal bracket] bus eps {eb} at {tb:.0f} K, telescope side eps {ec} at {tc:.0f} K, core eps {ek} to {tt:.0f} K, alpha {a:.3f}: closure {bal['closure']:+.1e}; L1 max {row['L1_max']:.1f} K, L5 max {row['L5_max']:.1f} K, L5 min {row['L5_min']:.1f} K", flush=True)
bracket = pd.DataFrame(rows)
bracket.to_csv(TABLES / "bracket.csv", index=False)
display(bracket.round(3))

# %% [markdown]
# ### 6.2 Layer Maps
# Map every layer of the reference case: the scene as built with the hottest inputs (Si absorptance one minus its reflectance, black boundaries at the top of their ranges).

# %%
# Draw the reference-case maps.
print("[thermal maps] drawing the reference-case temperature map of every layer", flush=True)
ref = (bus_eps[-1], cold_eps[-1], core_eps[-1], si_alpha[-1], bus_k[-1], cold_k[-1], top_k[-1])
st_r = stack
temp_r = temps[ref]
uv_r = np.c_[(st_r.patch_centre - frame0[0]) @ frame0[1], (st_r.patch_centre - frame0[0]) @ frame0[2]]
fig, axes = plt.subplots(n_layers, 1, figsize=(9, 3.4 * n_layers))
for li, axis in enumerate(axes):
    m = st_r.patch_layer == li
    sc = axis.scatter(uv_r[m, 0], uv_r[m, 1], c=temp_r[m], s=9 * (KNOBS["patch_m"] / 0.5) ** 2, marker="s", cmap="inferno")
    fig.colorbar(sc, ax=axis, label="K")
    axis.set_aspect("equal")
    axis.set_title(f"layer {li + 1}: {temp_r[m].min():.0f} to {temp_r[m].max():.0f} K", fontsize=9)
axes[-1].set_xlabel("long axis m")
fig.tight_layout()
fig.savefig(FIGURES / "layer_maps.png", dpi=100)
(FIGURES / "layer_maps.sidecar.json").write_text(json.dumps({"case": list(ref), "patch_m": KNOBS["patch_m"], "per_layer_k": [[float(temp_r[st_r.patch_layer == i].min()), float(temp_r[st_r.patch_layer == i].max())] for i in range(n_layers)]}, indent=2))
pd.DataFrame({"patch": np.arange(st_r.n_patch), "layer": st_r.patch_layer + 1, "u_m": uv_r[:, 0], "v_m": uv_r[:, 1], "area_m2": st_r.patch_area, "temperature_k": temp_r}).to_parquet(TABLES / "reference_temperatures.parquet")
print(f"[thermal maps] reference case {ref}; wrote {FIGURES / 'layer_maps.png'} and the patch table", flush=True)
plt.show()

# %% [markdown]
# ### 6.3 Radial Profiles
# Plot each layer's median, hottest and coldest patch temperature against the normalised elliptical radius for the reference case, with the published values.

# %%
# Draw the radial profiles.
print(f"[thermal profiles] binning the reference case into {len(bins) - 1} radial bins per layer", flush=True)
s_r = np.hypot(uv_r[:, 0] / half[0], uv_r[:, 1] / half[1])
fig, ax = plt.subplots(figsize=(9, 5))
colors = plt.cm.viridis(np.linspace(0, 0.9, n_layers))
profile_rows = []
for li in tqdm(range(n_layers), desc="profiles"):
    m = st_r.patch_layer == li
    idx = np.digitize(s_r[m], bins)
    for k in range(1, len(bins)):
        sel = temp_r[m][idx == k]
        if len(sel):
            profile_rows.append({"layer": li + 1, "s": 0.5 * (bins[k] + bins[k - 1]), "median_k": float(np.median(sel)), "max_k": float(sel.max()), "min_k": float(sel.min())})
    prof = pd.DataFrame([r for r in profile_rows if r["layer"] == li + 1])
    ax.plot(prof.s, prof.median_k, color=colors[li], label=f"layer {li + 1}")
    ax.fill_between(prof.s, prof.min_k, prof.max_k, color=colors[li], alpha=0.15)
for name, value in published.items():
    ax.axhline(value, ls=":", color="#3a3a3a")
    ax.text(1.0, value, f" NASA {name} {value:.0f} K", fontsize=7, va="bottom", ha="right")
ax.set_xlabel("normalised elliptical radius")
ax.set_ylabel("K")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES / "radial_profiles.png", dpi=110)
pd.DataFrame(profile_rows).to_csv(TABLES / "radial_profiles.csv", index=False)
(FIGURES / "radial_profiles.sidecar.json").write_text(json.dumps({"case": list(ref), "published": published}, indent=2))
print(f"[thermal profiles] wrote {FIGURES / 'radial_profiles.png'}", flush=True)
plt.show()

# %% [markdown]
# ### 6.4 Published Comparison
# Show the model's spread over the input bracket beside each published value.

# %%
# Draw the bracket against the published values.
print(f"[thermal comparison] drawing the model spread over {len(bracket)} input combinations beside {len(published)} published values", flush=True)
fig, ax = plt.subplots(figsize=(8, 3.5))
for k, (name, value) in enumerate(published.items()):
    lo, hi = bracket[name].min(), bracket[name].max()
    ax.plot([lo, hi], [k, k], lw=8, color="#76b900", solid_capstyle="butt", label="model bracket" if k == 0 else None)
    ax.plot(value, k, marker="D", color="#e0533d", ms=9, label="NASA" if k == 0 else None)
    ax.text(hi + 4, k, f"{lo:.0f} to {hi:.0f} K; NASA {value:.0f} K", va="center", fontsize=8)
ax.set_yticks(range(len(published)), list(published))
ax.set_xlabel("K")
ax.legend(fontsize=8, loc="upper center")
fig.tight_layout()
fig.savefig(FIGURES / "published_comparison.png", dpi=110)
(FIGURES / "published_comparison.sidecar.json").write_text(json.dumps({k: {"published_k": v, "model_min_k": float(bracket[k].min()), "model_max_k": float(bracket[k].max())} for k, v in published.items()}, indent=2))
print("[thermal comparison] " + "; ".join(f"{k} model {bracket[k].min():.0f}-{bracket[k].max():.0f} K against NASA {v:.0f} K" for k, v in published.items()), flush=True)
plt.show()

# %% [markdown]
# ## 7. Damage Hot Spot
# Perforate layer 1 at the energy of the largest JWST impact on record and follow the sunlight the hole admits onto layer 2: an exact specular trace between the two films with the solar disc and every bounce, then the film's in-plane conduction against the radiation of its excess emission, over every sourced input range.

# %% [markdown]
# ### 7.1 Spot Inputs
# The impact energy, speed and density give the projectile; Kent's measured hole and Neish-Kibe's equation bracket the hole; NASA's measured double-aluminized Kapton and Sheldahl's specification bracket the film's sheet resistance; the Sun's apparent diameter and NASA's centre gap set the penumbra; the healthy layer 2 centre temperatures set the background.

# %%
# Read the spot inputs and build the bracket axes.
sampler.set_phase("damage spot")
spot_cfg = cfg["damage_spot"]
k_spot, k_perf = spot_cfg["spot_layer"] - 1, spot_cfg["perforated_layer"] - 1


def fact_text(source, name):
    """Matched values of one fact as the document prints them."""
    return ast.literal_eval(facts[(facts.source_id == source) & (facts.fact == name)]["values"].iloc[0])


imp, film_cfg = spot_cfg["impact"], spot_cfg["film"]
env_rows = pd.read_csv(IMPACT_ATTEMPT / f"outputs/tables/{imp['speed']['table']}.csv")
speed_ms = float(env_rows[(env_rows.target == imp["speed"]["target"]) & (env_rows.attitude == imp["speed"]["attitude"])][imp["speed"]["field"]].iloc[0]) * 1e3
e_range = fact(imp["energy_j"]["source"], imp["energy_j"]["range"])
energies = {"range low": e_range[0], "best": fact(imp["energy_j"]["source"], imp["energy_j"]["best"])[0], "range high": e_range[1]}
density = fact(imp["density"]["source"], imp["density"]["fact"])[0] * 1e3  # g/cm3 to kg/m3
t_perf = fact(film_cfg["thickness"]["source"], film_cfg["thickness"]["perforated"])[0] * 1e-3
t_spot = fact(film_cfg["thickness"]["source"], film_cfg["thickness"]["spot"])[0] * 1e-3
nk_a, nk_b, nk_c = sf.perforation_inputs(SOURCES_ATTEMPT)["nk"]
sr_meas, sr_ceil = film_cfg["sheet_resistance"]
r4k = fact(sr_meas["source"], sr_meas["fact"])[0]
rrr = fact(sr_meas["source"], sr_meas["times"])
r_ceiling = fact(sr_ceil["source"], sr_ceil["fact"])[0]
lorenz = fact(film_cfg["lorenz"]["source"], film_cfg["lorenz"]["fact"])[0] * 1e-8  # the scan drops the exponent; the fact's unit records it
wf_pct = fact(film_cfg["lorenz"]["source"], film_cfg["lorenz"]["check"])[1]
k4k, t4k = fact("tuttle_2008", "k4k_w_k_sq")
k4k *= 1e-6  # the fact's unit is 1e-6 W/K per square
kapton_k = float(fact_text(film_cfg["polyimide"]["source"], film_cfg["polyimide"]["fact"])[film_cfg["polyimide"]["field"]])
sides = int(film_cfg["aluminium_sides"]["value"])
sun_half = np.deg2rad(fact(spot_cfg["penumbra"]["sun"]["source"], spot_cfg["penumbra"]["sun"]["fact"])[0] / 2 / 3600) * au_km / r_km
alpha_up = vda_alpha  # the perforated layer's back face carries VDA in the coating map
eps_spot = fs.effective_emittance(eps_sun[k_spot], eps_space[k_perf]) + fs.effective_emittance(eps_space[k_spot], eps_sun[k_spot + 1])
holes = []
for e_name, e_j in tqdm(energies.items(), desc='sunshield_thermal_v1: Read the spot inputs and build the bra', leave=False):
    d = fs.projectile_diameter(e_j, speed_ms, density)
    for law in spot_cfg["hole"]:
        dh = d if law["law"] == "Kent" else sf.neish_kibe_hole(d / t_perf, nk_a, nk_b, nk_c) * t_perf
        holes.append({"energy": e_name, "energy_j": e_j, "projectile_mm": d * 1e3, "dp_over_t": d / t_perf, "law": law["law"], "hole_mm": dh * 1e3})
holes = pd.DataFrame(holes)
films = [{"film": f"Tuttle measured, RRR {x}", "r_warm": r4k * x, "rrr": x} for x in rrr] + [{"film": f"Sheldahl ceiling, RRR {x}", "r_warm": r_ceiling, "rrr": x} for x in rrr]
zone = (stack.patch_layer == k_spot) & (s_r < CENTRE_S)
if not zone.any():
    raise RuntimeError(f"no layer {k_spot + 1} patch centre lies inside the centre zone s < {CENTRE_S} at a {KNOBS['patch_m']} m patch edge; refine the patches or widen DT_THERMAL_CENTRE_S")
background = {}
for case, temp in temps.items():
    background.setdefault(case[3], []).append(float((temp[zone] * stack.patch_area[zone]).sum() / stack.patch_area[zone].sum()))
t_bg = {a: (min(v), max(v)) for a, v in background.items()}
ref_bg = float((temp_r[zone] * stack.patch_area[zone]).sum() / stack.patch_area[zone].sum())


def cond_of(film):
    """Sheet conductance of one film case as a function of temperature on the device."""
    return lambda t: fs.sheet_conductance(t, film["r_warm"], film["rrr"], lorenz, sides, kapton_k, t_spot, xp=cp)


healing = [float(np.sqrt(fs.sheet_conductance(t, f["r_warm"], f["rrr"], lorenz, sides, kapton_k, t_spot) / (4 * tm.SIGMA * eps_spot * t**3))) for f in films for pair in t_bg.values() for t in pair]
r_domain = SPOT["domain_lengths"] * max(healing)
spot_inputs = pd.DataFrame([
    {"value": "impact energy (J)", "number": list(energies.values()), "source": "Moorhead 2023: the largest JWST impact and its stated range"},
    {"value": "impact speed (km/s)", "number": speed_ms / 1e3, "source": f"median TM-4527 speed of {IMPACT_ATTEMPT.name}"},
    {"value": "meteoroid density (kg/m3)", "number": density, "source": "arXiv:2512.10915"},
    {"value": "perforated and spot film thickness (mm)", "number": [t_perf * 1e3, t_spot * 1e3], "source": "NASA Webb's Sunshield page"},
    {"value": "Neish-Kibe equation 3 constants a, b, c", "number": [nk_a, nk_b, nk_c], "source": "Neish and Kibe 2001"},
    {"value": "sheet resistance per side at 4.2 K (ohm/sq) and RRR", "number": [r4k, *rrr], "source": "Tuttle et al., NTRS 20080045503"},
    {"value": "sheet resistance ceiling per side (ohm/sq)", "number": r_ceiling, "source": "Sheldahl Red Book, two-sided VDA polyimide"},
    {"value": "Lorenz number (W ohm/K2)", "number": lorenz, "source": "Tuttle et al., as the paper applies it"},
    {"value": "Kapton conductivity (W/m K)", "number": kapton_k, "source": "DuPont Kapton HN at 296 K, standing in for Kapton E"},
    {"value": "aluminium sides", "number": sides, "source": "TFAWS 2023 Si-Al-Kapton sun face, Menzel 2023 VDA back"},
    {"value": "solar half-angle at JWST (arcsec)", "number": float(np.rad2deg(sun_half) * 3600), "source": "NASA Sun fact sheet apparent diameter, scaled to the Horizons distance"},
    {"value": "spot layer effective emittance to its neighbours", "number": eps_spot, "source": "coating map: layer 2 Si and VDA faces against layer 1 VDA and layer 3 VDA"},
    {"value": "layer 2 centre background by Si absorptance (K)", "number": {k: [round(v, 2) for v in pair] for k, pair in t_bg.items()}, "source": f"bracket temperatures, area-weighted over {int(zone.sum())} centre patches"},
    {"value": "healing lengths (mm)", "number": [round(min(healing) * 1e3, 1), round(max(healing) * 1e3, 1)], "source": "sqrt(sheet conductance over 4 sigma eps T^3) over the film and background cases"}])
spot_inputs.to_csv(TABLES / "spot_inputs.csv", index=False)
holes.to_csv(TABLES / "spot_holes.csv", index=False)
print(f"[thermal spot] speed {speed_ms / 1e3:.2f} km/s, density {density:.0f} kg/m3, energies {energies} J; projectiles {holes.projectile_mm.unique().round(3).tolist()} mm on {t_perf * 1e3:.3f} mm layer {k_perf + 1}; holes {holes.hole_mm.round(3).tolist()} mm", flush=True)
print(f"[thermal spot] film: R4K {r4k} ohm/sq, RRR {rrr}, ceiling {r_ceiling} ohm/sq, Lorenz {lorenz:.3e}, Kapton {kapton_k} W/m K over {t_spot * 1e3:.3f} mm, {sides} sides; eps_spot {eps_spot:.5f}; sun half-angle {np.rad2deg(sun_half) * 3600:.1f} arcsec; backgrounds {t_bg} K over {int(zone.sum())} patches; grid radius {r_domain * 1e3:.0f} mm", flush=True)
display(spot_inputs)
display(holes.round(4))

# %% [markdown]
# ### 7.2 Solver Checks
# Wiedemann-Franz against NASA's measured 4 K conductance, the solver in its linear limit against the closed-form disc solution, and the reference spot over the grid and ray ladders. The reference spot is Moorhead's best energy with Kent's hole, the hotter Si absorptance, the lower-conductance film, the narrower gap and the reference case's background.

# %%
# Check the conversion and the solver, and run the reference spot ladders.
k_wf = sides * lorenz * t4k / r4k
wf_dev = abs(k_wf / k4k - 1)
print(f"[thermal spot] Wiedemann-Franz at {t4k} K: {k_wf:.3e} W/K per square against Tuttle's measured {k4k:.3e} ({k_wf / k4k - 1:+.2%}; the paper states {wf_pct:.0f} percent)", flush=True)
ref_hole = float(holes[(holes.energy == "best") & (holes.law == "Kent")].hole_mm.iloc[0]) * 1e-3 / 2
ref_alpha, ref_gap = si_alpha[-1], min(centre_gap_in) * INCH
ref_film = min(films, key=lambda f: float(fs.sheet_conductance(ref_bg, f["r_warm"], f["rrr"], lorenz, sides, kapton_k, t_spot)))
a_low = {a: (a if k_spot in si_layers else vda_alpha) for a in si_alpha}


def run_spot(hole_r, gap_m, alpha, film, t_inf, knobs):
    """One traced and solved spot: cell edges, rise per cell, the trace record and the balance."""
    edges = fs.radial_grid(hole_r, r_domain, knobs)
    lower, _upper, tr = fs.trace_admitted(hole_r, gap_m, sun_half, a_low[alpha], alpha_up, edges, knobs)
    t, bal = fs.solve_spot(edges, lower * irradiance * np.pi * hole_r**2, cond_of(film), eps_spot, t_inf, knobs)
    return edges, cp.asnumpy(t - t_inf), tr, bal


edges_ref = fs.radial_grid(ref_hole, r_domain, SPOT)
k_lin = float(cond_of(ref_film)(cp.asarray(ref_bg)))
h_lin = 4 * tm.SIGMA * eps_spot * ref_bg**3
flux_lin = a_low[ref_alpha] * irradiance
t_lin, b_lin = fs.solve_spot(edges_ref, flux_lin * fs.disc_overlap(edges_ref, ref_hole), None, eps_spot, ref_bg, SPOT, linear=(k_lin, h_lin))
rc_ref = 0.5 * (edges_ref[1:] + edges_ref[:-1])
closed = fs.disc_rise(cp.asarray(rc_ref), ref_hole, flux_lin, k_lin, h_lin)
lin_err = float(cp.abs(t_lin - ref_bg - closed).max() / closed.max())
print(f"[thermal spot] linear limit on {len(rc_ref)} cells: peak {b_lin['peak_rise_k']:.4f} K against the closed form {float(closed.max()):.4f} K, largest difference {lin_err:.2e} of the peak, closure {b_lin['closure']:+.1e}", flush=True)
spot_ladder = []
for kind, ladder in (("grid", SPOT_REFINE_LADDER), ("rays", SPOT_RAY_LADDER)):
    for f in tqdm(ladder, desc=f"spot {kind} ladder"):
        kn = {**SPOT, "dr_frac": SPOT["dr_frac"] / f, "growth": 1 + (SPOT["growth"] - 1) / f} if kind == "grid" else {**SPOT, "rays": int(SPOT["rays"] * f)}
        t0 = time.perf_counter()
        e_l, rise_l, tr_l, bal_l = run_spot(ref_hole, ref_gap, ref_alpha, ref_film, ref_bg, kn)
        spot_ladder.append({"ladder": kind, "factor": f, "cells": len(e_l) - 1, "rays": kn["rays"], "peak_rise_k": float(rise_l[0]), "lower_frac": tr_l["lower"], "trace_closure": tr_l["closure"], "energy_closure": bal_l["closure"], "seconds": time.perf_counter() - t0})
        print(f"[thermal spot] {kind} x{f}: {len(e_l) - 1} cells, {kn['rays']} rays, peak rise {rise_l[0]:.4f} K, layer 2 absorbs {tr_l['lower']:.5f} of the admitted beam, closures {tr_l['closure']:+.1e} and {bal_l['closure']:+.1e}, {time.perf_counter() - t0:.1f} s", flush=True)
spot_ladder = pd.DataFrame(spot_ladder)
spot_ladder.to_csv(TABLES / "spot_ladder.csv", index=False)


def conv_change(kind):
    """Peak change from production to the next ladder point beyond it, as a fraction of production."""
    sub = spot_ladder[spot_ladder.ladder == kind].sort_values("factor")
    prod = float(sub[sub.factor == 1].peak_rise_k.iloc[0])
    beyond = sub[sub.factor > 1]
    return abs(float(beyond.peak_rise_k.iloc[0]) / prod - 1) if len(beyond) else float("inf")


conv_grid, conv_rays = conv_change("grid"), conv_change("rays")
print(f"[thermal spot] peak change to the finer grid {conv_grid:.2e}, to more rays {conv_rays:.2e}", flush=True)
display(spot_ladder.round(6))

# %% [markdown]
# ### 7.3 Spot Bracket
# Trace and solve every combination of impact energy, hole law, Si absorptance, film, gap and background; one trace serves every film and background of its hole, absorptance and gap.

# %%
# Solve the spot bracket.
spot_rows, spot_profiles = [], {}
combos = list(itertools.product(holes.itertuples(), si_alpha, centre_gap_in))
for h_row, a, g_in in tqdm(combos, desc="spot traces"):
    hole_r, gap_m = h_row.hole_mm * 1e-3 / 2, g_in * INCH
    edges = fs.radial_grid(hole_r, r_domain, SPOT)
    lower, _upper, tr = fs.trace_admitted(hole_r, gap_m, sun_half, a_low[a], alpha_up, edges, SPOT)
    p_in = irradiance * np.pi * hole_r**2
    rc = 0.5 * (edges[1:] + edges[:-1])
    for film, t_inf in itertools.product(films, t_bg[a]):
        t, bal = fs.solve_spot(edges, lower * p_in, cond_of(film), eps_spot, t_inf, SPOT)
        rise = cp.asnumpy(t - t_inf)
        row = {"energy": h_row.energy, "energy_j": h_row.energy_j, "law": h_row.law, "hole_mm": h_row.hole_mm, "alpha_si": a, "gap_in": g_in, "film": film["film"], "background_k": t_inf,
               "admitted_mw": p_in * 1e3, "layer2_frac": tr["lower"], "layer1_frac": tr["upper"], "escaped_frac": tr["escaped"], "unresolved_frac": tr["unresolved"], "trace_closure": tr["closure"],
               "peak_rise_k": float(rise[0]), "r_half_mm": float(rc[np.argmax(rise < 0.5 * rise[0])] * 1e3), "r_tenth_mm": float(rc[np.argmax(rise < 0.1 * rise[0])] * 1e3),
               "energy_closure": bal["closure"], "boundary_frac": bal["boundary_frac"], "iterations": bal["iterations"]}
        spot_rows.append(row)
        spot_profiles[len(spot_rows) - 1] = (rc, rise)
    print(f"[thermal spot] {h_row.energy} {h_row.energy_j:.0f} J, {h_row.law} hole {h_row.hole_mm:.3f} mm, alpha {a:.3f}, gap {g_in:.0f} in: layer 2 absorbs {tr['lower']:.4f}, escaped {tr['escaped']:.4f}; peak rise {min(r['peak_rise_k'] for r in spot_rows[-2 * len(films):]):.2f} to {max(r['peak_rise_k'] for r in spot_rows[-2 * len(films):]):.2f} K", flush=True)
spot = pd.DataFrame(spot_rows)
spot.to_csv(TABLES / "spot_bracket.csv", index=False)
spot_summary = spot.groupby(["energy", "law"], sort=False).agg(energy_j=("energy_j", "first"), hole_mm=("hole_mm", "first"), peak_min_k=("peak_rise_k", "min"), peak_max_k=("peak_rise_k", "max"),
                                                                r_half_min_mm=("r_half_mm", "min"), r_half_max_mm=("r_half_mm", "max"), r_tenth_max_mm=("r_tenth_mm", "max")).reset_index()
spot_summary.to_csv(TABLES / "spot_summary.csv", index=False)
print(f"[thermal spot] {len(spot)} cases: peak rise {spot.peak_rise_k.min():.2f} to {spot.peak_rise_k.max():.2f} K; Moorhead's best energy {spot[spot.energy == 'best'].peak_rise_k.min():.2f} to {spot[spot.energy == 'best'].peak_rise_k.max():.2f} K", flush=True)
display(spot_summary.round(3))

# %% [markdown]
# ### 7.4 Spot Profile & Map
# Plot the rise against radius for the reference spot, the coolest and the hottest case at Moorhead's best energy, and the whole bracket's hottest case, with the closed form in the linear limit; map the reference spot and the bracket's hottest case on layer 2.

# %%
# Draw the spot profiles and maps.
print(f"[thermal spot] drawing the profiles of {len(spot)} cases and the maps of the reference and hottest spots", flush=True)
e_ref, rise_ref, tr_ref, bal_ref = run_spot(ref_hole, ref_gap, ref_alpha, ref_film, ref_bg, SPOT)
rc_r = 0.5 * (e_ref[1:] + e_ref[:-1])
best = spot[spot.energy == "best"]
picks = {"best energy, coolest case": int(best.peak_rise_k.idxmin()), "best energy, hottest case": int(best.peak_rise_k.idxmax()), "whole bracket, hottest case": int(spot.peak_rise_k.idxmax())}
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
ax = axes[0]
ax.plot(rc_r * 1e3, rise_ref, color="#76b900", lw=2.5, label=f"reference spot, traced beam, peak {rise_ref[0]:.2f} K")
ax.plot(rc_ref * 1e3, cp.asnumpy(closed), ":", color="k", label="solver check: closed form for the first-hit disc alone, linear limit")
for (label, i), color in zip(picks.items(), ("tab:blue", "tab:orange", "tab:red"), strict=True):
    rc_p, rise_p = spot_profiles[i]
    ax.plot(rc_p * 1e3, rise_p, color=color, label=f"{label}: {spot.loc[i, 'energy_j']:.0f} J, {spot.loc[i, 'law']}, {rise_p[0]:.1f} K")
ax.set_xscale("log")
ax.set_xlabel("radius on layer 2 (mm)")
ax.set_ylabel("rise over the healthy layer 2 (K)")
ax.legend(fontsize=7)
ax.set_title("hot spot under a layer 1 perforation")
half_w = SPOT_MAP_HALF_M
xs = np.linspace(-half_w, half_w, SPOT_MAP_PIXELS)
gx, gy = np.meshgrid(xs, xs)
for axis, (title, rc_m, rise_m, hole_m) in zip(axes[1:], [("reference spot", rc_r, rise_ref, ref_hole), ("whole bracket, hottest case", *spot_profiles[picks["whole bracket, hottest case"]], spot.loc[picks["whole bracket, hottest case"], "hole_mm"] * 1e-3 / 2)], strict=True):
    img = np.interp(np.hypot(gx, gy), rc_m, rise_m)
    im = axis.imshow(img, extent=[-half_w * 1e3, half_w * 1e3, -half_w * 1e3, half_w * 1e3], origin="lower", cmap="inferno")
    axis.add_patch(plt.Circle((0, 0), hole_m * 1e3, fill=False, color="#76b900", lw=1))
    fig.colorbar(im, ax=axis, label="K above the healthy film")
    axis.set_title(f"{title}: peak {rise_m[0]:.2f} K, hole {2 * hole_m * 1e3:.2f} mm (green)", fontsize=9)
    axis.set_xlabel("mm")
fig.tight_layout()
fig.savefig(FIGURES / "spot_profiles.png", dpi=110)
(FIGURES / "spot_profiles.sidecar.json").write_text(json.dumps({"reference": {"energy_j": energies["best"], "law": "Kent", "hole_mm": 2 * ref_hole * 1e3, "alpha_si": ref_alpha, "film": ref_film["film"], "gap_in": ref_gap / INCH, "background_k": ref_bg,
                                                                              "peak_rise_k": float(rise_ref[0]), "trace": tr_ref, "balance": bal_ref},
                                                                "picks": {k: spot.loc[i].to_dict() for k, i in picks.items()}, "linear_check": {"peak_k": b_lin["peak_rise_k"], "closed_form_peak_k": float(closed.max()), "max_frac": lin_err}}, indent=2, default=float))
print(f"[thermal spot] reference peak {rise_ref[0]:.3f} K, half at {rc_r[np.argmax(rise_ref < 0.5 * rise_ref[0])] * 1e3:.2f} mm; wrote {FIGURES / 'spot_profiles.png'}", flush=True)
plt.show()

# %% [markdown]
# ## 8. Gaps, Gates & Summary
# Record what the inputs do not settle, evaluate the gates, plot the compute use and write the summary.

# %% [markdown]
# ### 8.1 Gaps & Gates
# The bookkeeping, convergence and scene checks, and the bracket test against each published temperature.

# %%
# Record the gaps and evaluate the gates.
gaps = pd.DataFrame([
    {"item": "boundary emittances", "finding": "no source states the bus or telescope-side exterior emittance; each is run between bare VDA and a black body", "consequence": "the core and cold-edge temperatures carry these bounds"},
    {"item": "telescope-side temperature", "finding": "TFAWS 2023 states only ceilings (OTE under 40 K, primary mirror cooled under 55 K); the side is run between the sky and the looser ceiling", "consequence": "the layer 5 minimum carries this bound"},
    {"item": "bus contact", "finding": "the bus mesh touches the layers over a fraction of a square metre at the core, where it attaches", "consequence": "the patches there see it at near-zero range; the shaded-patch bound gate checks they stay physical"},
    {"item": "occluder infrared", "finding": "the solar array, antenna, booms, sun-side blankets and secondary support cast solar shadows but do not radiate; their temperatures are not sourced", "consequence": "infrared from the sun-heated blankets and the solar array onto layer 1 is missing"},
    {"item": "core profile", "finding": "the tower and telescope-side blankets follow a temperature linear in distance from the tower base, from the bus temperature to the primary mirror goals, a structural rule fixed before any result; the hub and rim where the layers converge are not resolved and no source states their temperatures, and the warm ISIM electronics compartment (OTIS 2019, 278 to 288 K) is not a separate body in the scene", "consequence": "warm core surfaces in view of layer 5 near the bus temperature, if they exist, are missing"},
    {"item": "attitude", "finding": "the beam is along the stack normal; the published maxima's attitude is not stated", "consequence": "this is the full-illumination bound"},
    {"item": "optical properties", "finding": "room-temperature beginning-of-life values; no temperature or ageing dependence is sourced", "consequence": "any end-of-life absorptance rise in NASA's model is absent"},
    {"item": "in-plane conduction", "finding": "left out of the healthy solve", "consequence": "a film conductance of order 1e-5 W/K is far below the radiative coupling of a half-metre patch; it enters the millimetre-scale damage spots"},
    {"item": "spot optics", "finding": "specular coatings, the beam along the stack normal as in the healthy model, and a solar disc of uniform radiance (no limb darkening)", "consequence": "the admitted power is the full-illumination bound; at an oblique Sun the reflected beam would leave a train of weaker spots"},
    {"item": "spot film", "finding": "the aluminium phonon resistance is taken linear in temperature, Kapton HN at 296 K stands in for Kapton E, and the 50 nm silicon carries no heat", "consequence": "the linear term understates the conductance below room temperature, so the rise is overstated rather than understated"},
    {"item": "spot surroundings", "finding": "layers 1 and 3 stay at their healthy temperatures, the heat layer 1's back absorbs near the hole is not solved, and the oblique projectile leaves layer 2's own hole a centre gap or more away", "consequence": "the spot sits on the healthy layer 2 balance as its background"},
    {"item": "spot hole", "finding": "Kent's measured hole (equal to the projectile) and Neish-Kibe's equation (followed by the SPH model) disagree at these ratios, the named perforation gap", "consequence": "both are run as the ends of the hole bracket"}])
gaps.to_csv(TABLES / "gaps.csv", index=False)
rr = ray_ladder.reciprocity.to_numpy()
conv_ray = max(abs(ray_ladder[c].iloc[-1] - ray_ladder[c].iloc[-2]) for c in published) if len(ray_ladder) > 1 else float("inf")
conv_patch = max(abs(patch_ladder[c].iloc[-1] - patch_ladder[c].iloc[-2]) for c in published) if len(patch_ladder) > 1 else float("inf")
conv_band = max(abs(band_ladder[c].iloc[-1] - band_ladder[c].iloc[-2]) for c in published) if len(band_ladder) > 1 else float("inf")
edge_dev = float((gaps_scene.edge_median_in / edge_gap_in - 1).abs().max())
gate_rows = [{"gate": "scene membranes against the stated layer count", "value": abs(len(membranes) - n_layers), "tolerance": 0},
             {"gate": "scene centre gaps outside an inch or two (pairs)", "value": int((~gaps_scene.centre_median_in.between(min(centre_gap_in), max(centre_gap_in))).sum()), "tolerance": 0},
             {"gate": "scene edge gaps against the stated value", "value": edge_dev, "tolerance": GATE_EDGE_GAP_FRAC},
             {"gate": "solar ray closure", "value": float(budget.ray_closure.abs().max()), "tolerance": GATE_RAY_CLOSURE},
             {"gate": "intercepted sunlight against Menzel 2023", "value": float(abs(budget.intercepted_kw.iloc[0] * 1e3 / solar_power - 1)), "tolerance": GATE_SOLAR_FRAC},
             {"gate": "infrared ray closure", "value": max(info["ray_closure"] for *_, info in production.values()), "tolerance": GATE_RAY_CLOSURE},
             {"gate": "energy closure", "value": float(bracket.energy_closure.abs().max()), "tolerance": GATE_ENERGY_CLOSURE},
             {"gate": "negative patch solutions", "value": int(bracket.negative_patches.max()), "tolerance": 0},
             {"gate": "reciprocity asymmetry over a fourfold ray increase", "value": float(rr[-1] / rr[-2]) if len(rr) > 1 else float("inf"), "tolerance": GATE_RECIPROCITY_RATIO},
             {"gate": "comparison temperatures between the two highest ray counts (K)", "value": conv_ray, "tolerance": GATE_RAY_CONV_K},
             {"gate": "comparison temperatures between the two finest patches (K)", "value": conv_patch, "tolerance": GATE_PATCH_CONV_K},
             {"gate": "comparison temperatures between the two highest core band counts (K)", "value": conv_band, "tolerance": GATE_CORE_BAND_K},
             {"gate": "core profile warm end over Core 2's stated warm end (K)", "value": float(max(bus_k) - core_warm_end), "tolerance": 0.0},
             {"gate": "hottest sun-side patch over Menzel's 400 K ceiling (K)", "value": float(bracket.L1_max.max() - sunside_max), "tolerance": 0.0},
             {"gate": "hottest shaded patch over the hottest body it can see (K)", "value": float((bracket.shaded_max - np.maximum(bracket.bus_k, bracket.L1_max)).max()), "tolerance": 0.0}]
for name, value in tqdm(published.items(), desc="bracket gates"):
    lo, hi = float(bracket[name].min()), float(bracket[name].max())
    gate_rows.append({"gate": f"published {name} {value:.0f} K outside the model bracket {lo:.0f}-{hi:.0f} K (K)", "value": max(lo - value, value - hi, 0.0), "tolerance": 0.0})
gate_rows += [{"gate": "Wiedemann-Franz against Tuttle's measured 4 K conductance (fraction)", "value": wf_dev, "tolerance": wf_pct / 100},
              {"gate": "spot solver against the closed-form disc in the linear limit (fraction of peak)", "value": lin_err, "tolerance": GATE_SPOT_ANALYTIC_FRAC},
              {"gate": "spot trace closure", "value": float(spot.trace_closure.abs().max()), "tolerance": GATE_SPOT_TRACE_CLOSURE},
              {"gate": "spot weight left unresolved (fraction)", "value": float(spot.unresolved_frac.max()), "tolerance": GATE_SPOT_TRACE_CLOSURE},
              {"gate": "spot energy closure", "value": float(spot.energy_closure.abs().max()), "tolerance": GATE_SPOT_ENERGY_CLOSURE},
              {"gate": "spot heat reaching the grid edge (fraction)", "value": float(spot.boundary_frac.abs().max()), "tolerance": GATE_SPOT_BOUNDARY_FRAC},
              {"gate": "spot peak change to the finer grid (fraction)", "value": conv_grid, "tolerance": GATE_SPOT_CONV_FRAC},
              {"gate": "spot peak change to more rays (fraction)", "value": conv_rays, "tolerance": GATE_SPOT_CONV_FRAC}]
gates = pd.DataFrame(gate_rows)
gates["pass"] = gates.value <= gates.tolerance
gates.to_csv(TABLES / "gates.csv", index=False)
print(f"[thermal gates] passed {int(gates['pass'].sum())} of {len(gates)}; failed: {gates.loc[~gates['pass'], 'gate'].tolist()}", flush=True)
display(gaps)
display(gates.round(6))

# %% [markdown]
# ### 8.2 Compute Usage & Summary
# Plot CPU, memory, device utilization, device memory, disk and network over the run, shaded by phase, and print the summary.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
print("[thermal compute] stopping the sampler and drawing the compute figure", flush=True)
compute = sampler.stop()
sampler.write(OUTPUT_ROOT / "compute.parquet")
compute["minutes"] = compute.elapsed_s / 60
figure, axes = plt.subplots(6, 1, figsize=(11, 12), sharex=True)
series = (("cpu_pct", "host CPU percent"), ("ram_used_gib", "host RAM GiB"), ("gpu_util_pct", "device util percent"), ("gpu_mem_mib", "device memory MiB"), ("disk_write_mib", "disk written MiB"), ("net_recv_mib", "network received MiB"))
for axis, (column, label) in zip(axes, series, strict=True):
    axis.plot(compute.minutes, compute[column], color="#76b900")
    axis.set_ylabel(label)
    for name, group in compute.groupby("phase", sort=False):
        axis.axvspan(group.minutes.min(), group.minutes.max(), alpha=0.08, color="#3a3a3a")
        if column == "cpu_pct":
            axis.text(group.minutes.min(), axis.get_ylim()[1] * 0.9, name, fontsize=7)
axes[-1].set_xlabel("minutes")
figure.tight_layout()
figure.savefig(FIGURES / "compute_usage.png", dpi=110)
phase_cost = compute.groupby("phase", sort=False).agg(minutes=("minutes", lambda v: float(v.max() - v.min())), gpu_util_median=("gpu_util_pct", "median"), gpu_mem_peak_mib=("gpu_mem_mib", "max")).reset_index()
(FIGURES / "compute_usage.sidecar.json").write_text(phase_cost.to_json(orient="records", indent=2))
display(phase_cost)
summary = {"gates_passed": int(gates["pass"].sum()), "gates": len(gates), "published": published,
           "bracket": {k: [float(bracket[k].min()), float(bracket[k].max())] for k in published}, "budget": budget_rows, "ray_ladder": ray_rows, "patch_ladder": patch_rows, "band_ladder": band_rows,
           "core_profile": {"tower_length_m": t_length, "bands": len(mids_prod), "top_k": top_k, "core_eps": core_eps},
           "reference_case": list(ref), "spot": {"reference_peak_k": float(rise_ref[0]), "bracket_peak_k": [float(spot.peak_rise_k.min()), float(spot.peak_rise_k.max())], "by_energy_and_law": spot_summary.to_dict(orient="records"),
                                                  "ladder": spot_ladder.to_dict(orient="records"), "linear_check_frac": lin_err, "wiedemann_franz_frac": wf_dev, "impact_attempt": str(IMPACT_ATTEMPT)},
           "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT), "checkpoints": str(CACHE)}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"[sunshield_thermal_v1 done] gates={summary['gates_passed']}/{summary['gates']} elapsed={summary['elapsed_s']}s checkpoints={CACHE}", flush=True)
plt.show()
