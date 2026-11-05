# %% [markdown]
# # 1. Sunshield Film Perforation
# Perforate free Kapton film with SPH on the GPU and compare the open hole with the two published laboratory datasets: the Neish and Kibe glass-bead shots into Kapton at 5 km/s and the Kent steel-sphere shots into 12.5 um Kapton.
#
# ## Contents
# - [1. Sunshield Film Perforation](#1-sunshield-film-perforation)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Inputs & Cases](#3-inputs--cases)
# - [4. Perforation Runs](#4-perforation-runs)
# - [5. Hole Growth & Views](#5-hole-growth--views)
# - [6. Laboratory Comparison](#6-laboratory-comparison)
# - [7. Cost, Gates & Summary](#7-cost-gates--summary)
#
# **Goal:** measure the hole a micrometeoroid opens in sunshield-class Kapton from the film's own shock and strength physics, and test it against held-out laboratory holes before it feeds the sunshield damage of the fault pack.
# **Deliverables:** hole growth curves, final top views with the measured and published holes, a cross-section video, hole over projectile diameter against both datasets, resolution convergence, GPU cost and a compute plot.
# **Acceptance:** each hole settles before its run ends, the Neish-Kibe cases agree with their equation 3 within the stated tolerance, the Kent case agrees with Kent's measured agreement, and the hole converges with resolution; every result is stated with its numbers whether or not it agrees.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
import json  # run records and sidecars
import os  # documented knobs
import subprocess  # device query and ffmpeg
import sys  # interpreter version
import time  # elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # hole voxel maps on the allocated GPU
import matplotlib.pyplot as plt  # growth curves, views and frames
import numpy as np  # host arrays
import pandas as pd  # run tables
import psutil  # host resources
from IPython.display import Video, display  # tables and the video in the executed notebook
from tqdm.auto import tqdm  # loop progress

import dtlib  # locate the package
from dtlib import damage_sources as ds  # digests
from dtlib import sph_crater as sc  # solver runs and dump reading
from dtlib import sph_film as sf  # film cases and the hole measure
from dtlib import telemetry  # background compute sampler

print(f"[film imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__}", flush=True)
print(f"[film imports] sph_film={sf.__file__} h5_python={sc.H5_PYTHON} stall_s={sc.STALL_S}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# The case knobs come from `sph_film`, so the notebook and the parallel case driver build identical cases; the gate and figure knobs follow. The Neish-Kibe tolerance defaults to the 7.92 percent mean error magnitude the paper quotes for its fitted contours, the only fit-quality figure it gives.

# %%
# Resolve the parameters and the output tree.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
MATERIALS_ATTEMPT = Path(os.environ["DT_SPH_MATERIALS_ATTEMPT"])  # the sph_materials_v1 attempt of catalog v2, with polyimide, 304 steel and Pyrex
SOURCES_ATTEMPT = Path(os.environ["DT_DAMAGE_SOURCES_ATTEMPT"])
KNOBS = sf.film_knobs(RUN_MODE)
BINARY = sc.crater_v2_knobs("full")["binary"]
CONVERTER = PACKAGE_ROOT / "tools/miluph_h5_to_npz.py"
POLL_S = float(os.environ.get("DT_SOURCES_POLL_S", "5"))
EXPECTED_GPUS = int(os.environ.get("DT_EXPECTED_GPUS", "1"))
NK_TOL = float(os.environ.get("DT_GATE_NK_TOL", "0.0792"))
PLATEAU_DUMPS = int(os.environ.get("DT_GATE_FILM_PLATEAU_DUMPS", "3"))  # last dumps over which the hole must have settled
PLATEAU_TOL = float(os.environ.get("DT_GATE_FILM_PLATEAU", "0.02"))
ENERGY_TOL = float(os.environ.get("DT_GATE_ENERGY_TOL", "0.01"))
RESOLUTION_TOL = float(os.environ.get("DT_GATE_FILM_RESOLUTION_FRAC", str(NK_TOL)))
VIDEO_FPS = int(os.environ.get("DT_SPH_VIDEO_FPS", "4"))
VIDEO_CASE = os.environ.get("DT_FILM_VIDEO_CASE", f"nk_r{KNOBS['resolution_ratio']:g}_L{KNOBS['nk_layers']}")  # the case rendered as a cross-section video
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
RUNS, TABLES, FIGURES, MEDIA = (OUTPUT_ROOT / name for name in ("runs", "tables", "figures", "media"))
for folder in tqdm((RUNS, TABLES, FIGURES, MEDIA), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
print(f"[film params] run_mode={RUN_MODE} attempt={ATTEMPT_ROOT} materials={MATERIALS_ATTEMPT.name} sources={SOURCES_ATTEMPT.name} binary={BINARY}", flush=True)
print(f"[film params] knobs={KNOBS} gates: NK {NK_TOL} plateau {PLATEAU_TOL} over {PLATEAU_DUMPS} dumps energy {ENERGY_TOL} resolution {RESOLUTION_TOL}", flush=True)

# %% [markdown]
# ### 2.3 Device & Compute Sampler
# Assert the scheduled GPU and start sampling CPU, memory, device, disk and network.

# %%
# Check the allocation and start the sampler.
devices = cp.cuda.runtime.getDeviceCount()
if devices != EXPECTED_GPUS:
    raise RuntimeError(f"expected {EXPECTED_GPUS} CUDA device(s) in the allocation, detected {devices}")
props = cp.cuda.runtime.getDeviceProperties(0)
smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
print(f"[film device] job={os.environ.get('SLURM_JOB_ID', 'absent')} device={props['name'].decode()} vram_gib={props['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()} smi='{smi}'", flush=True)
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("inputs")
print(f"[film compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ## 3. Inputs & Cases
# Load the gated film and projectile materials, read the laboratory values from their documents, and derive the cases.

# %% [markdown]
# ### 3.1 Materials
# Verify every table against its recorded digest and print the film and projectile records the runs use.

# %%
# Load the materials and verify the tables.
materials = json.loads((MATERIALS_ATTEMPT / "outputs/materials.json").read_text())
for mid in tqdm(("polyimide", "pyrex", "steel_304"), desc="tables"):
    digest = ds.sha256_file(materials[mid]["eos_table"])
    if digest != materials[mid]["eos_sha256"]:
        raise RuntimeError(f"{mid} table digest {digest[:12]} differs from the record {materials[mid]['eos_sha256'][:12]}")
    m = materials[mid]
    print(f"[film materials] {mid}: rho0 {m['rho0_kgm3']:.0f} kg/m3, bulk cs {m['bulk_cs_ms']:.0f} m/s, G {m['shear_pa'] / 1e9:.2f} GPa, yield {m['yield_pa'] / 1e6:.0f} MPa ({m.get('yield_route', 'route in strength.csv')})", flush=True)
gates_m = pd.read_csv(MATERIALS_ATTEMPT / "outputs/tables/gates.csv")
print(f"[film materials] materials attempt gates passed {int(gates_m['pass'].sum())} of {len(gates_m)}", flush=True)

# %% [markdown]
# ### 3.2 Laboratory Values
# Read the Neish-Kibe equation 3 constants, the JWST and Kent film thicknesses, Kent's measured agreement and shot table.

# %%
# Read the laboratory values from the sources attempt.
FILM = sf.film_profile(SOURCES_ATTEMPT, MATERIALS_ATTEMPT)
inputs = sf.perforation_inputs(SOURCES_ATTEMPT, FILM)
a, b, c = inputs["nk"]
KENT_TOL = float(os.environ.get("DT_GATE_KENT_TOL", str(max(inputs["kent_tolerance_pct"]) / 100)))
print(f"[film facts] Neish-Kibe equation 3: dp/T = {c} + (Dh/T)(1 - {a}^(Dh/T + {b})); JWST layers 2 to 5 {inputs['film_m'] * 1e6:.1f} um; Kent film {inputs['kent_film_m'] * 1e6:.1f} um", flush=True)
print(f"[film facts] Kent: hole diameters track projectile diameters within {inputs['kent_tolerance_pct']} percent over f/d 1/8 to 1/80; gate tolerance {KENT_TOL}", flush=True)
display(inputs["kent_shots"])

# %% [markdown]
# ### 3.3 Cases
# The Neish-Kibe ratio ladder uses Pyrex beads at the light-gas gun speed on the JWST film; one ratio repeats over the resolution ladder; the Kent case is a steel sphere at the median speed of Kent's good shots, with the film setting the spacing.

# %%
# Build the case table.
scenarios = sf.perforation_scenarios(inputs, materials, KNOBS, FILM)
scen = pd.DataFrame(scenarios)
scen["dp_over_t"] = scen.diameter / scen.thickness
scen["nk_dh_over_dp"] = scen.nk_dh / scen.diameter
scen.to_csv(TABLES / "scenarios.csv", index=False)
print(f"[film cases] {len(scen)} cases: {scen.name.tolist()}", flush=True)
display(scen[["name", "projectile", "thickness", "diameter", "dp_over_t", "speed", "layers", "dx", "radius", "t_end", "nk_dh_over_dp"]])

# %% [markdown]
# ## 4. Perforation Runs
# Run each case through the module supervisor; a case the parallel driver finished with identical inputs is a cache hit.

# %% [markdown]
# ### 4.1 Run Supervisor
# One function writes the particles and the material file, runs or reuses the solver, and keeps every heartbeat.

# %%
# Define the run supervisor and the heartbeat log.
heartbeat_rows = []


def heartbeat(name):
    """Return a heartbeat callback that prints and stores one row per poll."""
    def log(row):
        if "resume" in row:
            print(f"[film resume] {name} {row}", flush=True)
            return
        heartbeat_rows.append({"run": name, **row})
        if row.get("stall") or len(heartbeat_rows) % 8 == 1:
            print(f"[film heartbeat] {name} t={row['t']:.3e} dt={row['dt']:.2e} progress={row['progress']:.1%} dumps={row['dumps']} elapsed={row['elapsed_s']:.0f}s", flush=True)
    return log


def run(s):
    """Build and run one perforation case."""
    sampler.set_phase(s["name"])
    particles, sml, names, nproj = sf.film_case(s, materials, KNOBS["seed"])
    dicts = sf.film_dicts(names, materials, materials[s["film"]]["yield_pa"])
    rec = sc.run_case(RUNS / s["name"], particles, names, materials, s["dx"], s["t_end"], KNOBS["sml_factor"], KNOBS["dumps"], KNOBS["rk_precision"], BINARY, heartbeat(s["name"]),
                      sml=sml, material_dicts=dicts, resume_binary=BINARY)
    print(f"[film run] {s['name']} cache={rec['cache']} job={rec.get('job')} particles={rec['particles']} projectile={nproj} elapsed={rec['elapsed_s']:.0f}s energy drift={rec['energy_drift']:.2e}", flush=True)
    return rec


print(f"[film supervisor] runs under {RUNS}; solver {BINARY.name}", flush=True)

# %% [markdown]
# ### 4.2 Run The Cases
# Smaller cases run first so results arrive early.

# %%
# Run or reuse every case.
records = {}
for s in tqdm(sorted(scenarios, key=lambda s: s["radius"] ** 2 / s["dx"] ** 3), desc="perforation cases"):
    records[s["name"]] = run(s)
print(f"[film runs] finished {list(records)}", flush=True)

# %% [markdown]
# ## 5. Hole Growth & Views
# Measure the hole in every dump: the equivalent-circle diameter of the region the main film sheet encloses around the impact point, the margin Neish and Kibe traced.

# %% [markdown]
# ### 5.1 Hole Growth
# The hole opens as the film fails and settles once the rim stops moving; the final value is the measurement and the last dumps show whether it settled.

# %%
# Measure the hole in every dump of every run.
sampler.set_phase("measure")
series, finals = {}, {}
for s in tqdm(scenarios, desc="holes"):
    tab, last = sf.hole_series(RUNS / s["name"], s, CONVERTER, KNOBS, xp=cp)
    series[s["name"]], finals[s["name"]] = tab, last
    tail = tab.dh.tail(PLATEAU_DUMPS)
    print(f"[film hole] {s['name']}: final Dh {tab.dh.iloc[-1] * 1e6:.2f} um, Dh/dp {tab.dh_over_dp.iloc[-1]:.3f} (Neish-Kibe {s['nk_dh'] / s['diameter']:.3f}); change over the last {PLATEAU_DUMPS} dumps {(tail.max() - tail.min()) / tail.iloc[-1]:.2%}; "
          f"film peak tension {tab.film_tension_peak_pa.max() / 1e6:.0f} MPa; projectile peak pressure {tab.projectile_p_peak_pa.max() / 1e9:.1f} GPa", flush=True)
pd.concat([t.assign(run=n) for n, t in series.items()]).to_csv(TABLES / "hole_growth.csv", index=False)
figure, axis = plt.subplots(figsize=(9, 5))
for s in scenarios:
    tab = series[s["name"]]
    (line,) = axis.plot(tab.time_s * 1e9, tab.dh_over_dp, marker="o", ms=3, label=s["name"])
    axis.axhline(s["nk_dh"] / s["diameter"], color=line.get_color(), ls=":", lw=0.8)
axis.set_xlabel("time ns")
axis.set_ylabel("hole diameter over projectile diameter")
axis.set_title("hole growth; dotted lines are Neish-Kibe equation 3 at each ratio", fontsize=9)
axis.legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "hole_growth.png", dpi=110)
(FIGURES / "hole_growth.sidecar.json").write_text(json.dumps({n: t[["time_s", "dh", "dh_over_dp"]].to_dict(orient="list") for n, t in series.items()}, indent=2))
print(f"[film figure] wrote {FIGURES / 'hole_growth.png'}", flush=True)
plt.show()

# %% [markdown]
# ### 5.2 Final Top Views
# Each panel shows the film at its last dump seen from the projectile side, coloured by height, with the measured hole and the Neish-Kibe hole drawn at the same scale.

# %%
# Draw the final top views.
print(f"[film figure] top views of {len(scenarios)} runs", flush=True)
cols = min(4, len(scenarios))
rows = int(np.ceil(len(scenarios) / cols))
figure, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows), squeeze=False)
for axis, s in zip(axes.ravel(), scenarios, strict=False):
    d = finals[s["name"]]
    x, film = d["x"], d["material_type"] == 0
    lim = 1.4 * max(s["nk_dh"], series[s["name"]].dh.iloc[-1], s["diameter"]) / 2
    sel = film & (np.abs(x[:, 0]) < lim) & (np.abs(x[:, 1]) < lim) & (np.abs(x[:, 2] + s["thickness"] / 2) < KNOBS["band_t"] * s["thickness"])
    axis.scatter(x[sel, 0] * 1e6, x[sel, 1] * 1e6, s=0.3, c=(x[sel, 2] + s["thickness"] / 2) / s["thickness"], cmap="viridis", vmin=-2, vmax=2)
    axis.add_patch(plt.Circle((0, 0), s["nk_dh"] / 2 * 1e6, fill=False, color="#76b900", lw=1.4, label="Neish-Kibe eq. 3"))
    axis.add_patch(plt.Circle((0, 0), series[s["name"]].dh.iloc[-1] / 2 * 1e6, fill=False, color="red", ls="--", lw=1.2, label="SPH hole"))
    axis.add_patch(plt.Circle((0, 0), s["diameter"] / 2 * 1e6, fill=False, color="white", ls=":", lw=1.0, label="projectile"))
    axis.set_aspect("equal")
    axis.set_xlim(-lim * 1e6, lim * 1e6)
    axis.set_ylim(-lim * 1e6, lim * 1e6)
    axis.set_title(f"{s['name']} at {series[s['name']].time_s.iloc[-1] * 1e9:.0f} ns", fontsize=8)
    print(f"[film figure] {s['name']}: {int(sel.sum())} film particles in view of half-width {lim * 1e6:.1f} um", flush=True)
for axis in axes.ravel()[len(scenarios):]:
    axis.axis("off")
axes[0, 0].legend(fontsize=6, loc="upper right")
figure.tight_layout()
figure.savefig(FIGURES / "hole_views.png", dpi=110)
(FIGURES / "hole_views.sidecar.json").write_text(json.dumps({s["name"]: {"dh_um": series[s["name"]].dh.iloc[-1] * 1e6, "nk_dh_um": s["nk_dh"] * 1e6, "dp_um": s["diameter"] * 1e6} for s in scenarios}, indent=2))
print(f"[film figure] wrote {FIGURES / 'hole_views.png'}", flush=True)
plt.show()

# %% [markdown]
# ### 5.3 Cross-Section Video
# Render a thin slice through the impact axis in every dump of one case: the film and the projectile as they meet, the debris cloud and the opening hole.

# %%
# Render the cross-section frames and encode the video.
vs = next(s for s in scenarios if s["name"] == VIDEO_CASE)
frames = MEDIA / f"{VIDEO_CASE}_frames"
frames.mkdir(parents=True, exist_ok=True)
dumps = sorted((RUNS / VIDEO_CASE).glob("impact.0*.h5"))
half = 1.3 * max(vs["nk_dh"], vs["diameter"]) / 2
print(f"[film video] {VIDEO_CASE}: {len(dumps)} dumps, slice |y| < {vs['dx'] * 1e6:.2f} um, half-width {half * 1e6:.1f} um", flush=True)
for i, dump in enumerate(tqdm(dumps, desc="frames")):
    d = sc.read_h5(dump, CONVERTER, fields=("x", "material_type", "time"))
    x, mat = d["x"], d["material_type"]
    sel = (np.abs(x[:, 1]) < vs["dx"]) & (np.abs(x[:, 0]) < half)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(x[sel & (mat == 0), 0] * 1e6, x[sel & (mat == 0), 2] * 1e6, s=1.0, color="#e8a33c", label="Kapton film")
    ax.scatter(x[sel & (mat == 1), 0] * 1e6, x[sel & (mat == 1), 2] * 1e6, s=1.0, color="#76b900", label=f"{vs['projectile']} projectile")
    ax.set_xlim(-half * 1e6, half * 1e6)
    ax.set_ylim(-1.2 * half * 1e6, 0.4 * half * 1e6)
    ax.set_aspect("equal")
    ax.set_xlabel("x um")
    ax.set_ylabel("z um")
    ax.set_title(f"{VIDEO_CASE} t = {float(np.ravel(d['time'])[0]) * 1e9:.1f} ns", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    fig.savefig(frames / f"frame_{i:04d}.png", dpi=100)
    plt.close(fig)
video = MEDIA / f"{VIDEO_CASE}_cross_section.mp4"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(VIDEO_FPS), "-i", str(frames / "frame_%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(video)], check=True)
print(f"[film video] wrote {video} ({video.stat().st_size} bytes, {len(dumps)} frames at {VIDEO_FPS} fps)", flush=True)
display(Video(str(video), embed=True, width=720))

# %% [markdown]
# ## 6. Laboratory Comparison
# Compare the settled holes with Neish-Kibe equation 3 inside its regime and with Kent's measured agreement at large projectiles, then check the hole against resolution.
#
# Each reference judges only the range its own measurements cover, at its own stated uncertainty. Neish and Kibe state that equation 3 is not intended to be valid outside the range of their data points, and its large-projectile tail is shaped by a dummy point at (101, 100); Kent measured holes directly for projectile-to-film ratios of 8 to 80 (f/d 1/8 to 1/80). Kent therefore judges the thin-film case and equation 3 the Neish-Kibe ladder.

# %% [markdown]
# ### 6.1 Hole Against Projectile Size
# Plot hole over projectile diameter against projectile diameter over film thickness: the SPH holes, equation 3, and Kent's measured band.

# %%
# Tabulate and plot the comparison.
rows = []
for s in tqdm(scenarios, desc="comparison"):
    tab = series[s["name"]]
    dh = tab.dh.iloc[-1]
    target = 1.0 if s["projectile"] == "steel_304" else s["nk_dh"] / s["diameter"]
    rows.append({"name": s["name"], "projectile": s["projectile"], "layers": s["layers"], "dp_over_t": s["diameter"] / s["thickness"], "dh_um": dh * 1e6, "dh_over_dp": dh / s["diameter"],
                 "nk_dh_over_dp": s["nk_dh"] / s["diameter"], "laboratory": "Kent" if s["projectile"] == "steel_304" else "Neish-Kibe", "laboratory_dh_over_dp": target,
                 "rel_error": dh / s["diameter"] / target - 1, "settle_change": float((tab.dh.tail(PLATEAU_DUMPS).max() - tab.dh.tail(PLATEAU_DUMPS).min()) / dh) if dh > 0 else float("inf")})
    print(f"[film compare] {s['name']}: Dh/dp {rows[-1]['dh_over_dp']:.3f} against {rows[-1]['laboratory']} {target:.3f}, error {rows[-1]['rel_error']:+.2%}", flush=True)
comp = pd.DataFrame(rows)
comp.to_csv(TABLES / "hole_comparison.csv", index=False)
grid = np.logspace(np.log10(0.2), np.log10(100), 200)
figure, axis = plt.subplots(figsize=(8, 5))
axis.plot(grid, [sf.neish_kibe_hole(r, a, b, c) / r for r in grid], color="#76b900", label="Neish-Kibe equation 3")
axis.axhspan(1 - KENT_TOL, 1 + KENT_TOL, xmin=0, xmax=1, color="#3a3a3a", alpha=0.15, label=f"Kent: hole = projectile within {KENT_TOL:.0%}, f/d 1/8 to 1/80")
axis.axvspan(8, 80, color="#3a3a3a", alpha=0.06)
for lab, group in comp.groupby("laboratory"):
    axis.scatter(group.dp_over_t, group.dh_over_dp, s=40, zorder=3, label=f"SPH, {lab} cases")
axis.set_xscale("log")
axis.set_xlabel("projectile diameter over film thickness")
axis.set_ylabel("hole diameter over projectile diameter")
axis.legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "hole_comparison.png", dpi=110)
(FIGURES / "hole_comparison.sidecar.json").write_text(comp.to_json(orient="records", indent=2))
print(f"[film figure] wrote {FIGURES / 'hole_comparison.png'}", flush=True)
display(comp.round(4))
plt.show()

# %% [markdown]
# ### 6.2 Resolution
# The resolution ratio repeats over the layer ladder; the hole at the two finest spacings is the convergence measure.

# %%
# Tabulate the hole against resolution.
ratio = KNOBS["resolution_ratio"]
res = comp[(comp.laboratory == "Neish-Kibe") & np.isclose(comp.dp_over_t, ratio)].sort_values("layers")
resolution_change = float(abs(res.dh_um.iloc[-1] / res.dh_um.iloc[-2] - 1)) if len(res) > 1 else float("nan")
res.to_csv(TABLES / "hole_resolution.csv", index=False)
print(f"[film resolution] ratio {ratio:g}: " + ", ".join(f"{r.layers} layers {r.dh_um:.2f} um" for r in res.itertuples()) + f"; change between the two finest {resolution_change:.2%}", flush=True)
display(res[["name", "layers", "dh_um", "dh_over_dp", "rel_error"]].round(4))

# %% [markdown]
# ### 6.3 Debris Spray
# The debris leaving the rear face is the spray that reaches the next sunshield layer. Measure its mass, speed and cone angle in the last dump, and fly it ballistically to a parallel layer at the spacings NASA gives: an inch or two apart at the centre and about ten inches at the edges. SPH does not resolve fragment sizes, so the spray is reported as spread and areal mass, not as holes.

# %%
# Read the layer spacings from the NASA page and measure the spray of every run.
page = ds.document_pages(SOURCES_ATTEMPT / "outputs/raw/nasa_webb_sunshield_page.html", "html")
spacing_hit = ds.find_fact(page, r"as close as an inch or (\w+) to each other at the center and around (\d+)")
words = {"one": 1, "two": 2, "three": 3, "four": 4}
inch = 0.0254
gaps = [inch, words[spacing_hit["groups"][0]] * inch, float(spacing_hit["groups"][1]) * inch]
print(f"[film spray] layer gaps from the NASA page (page {spacing_hit['page']}): {[round(g * 100, 2) for g in gaps]} cm", flush=True)
spray_rows, foot_rows = [], []
for s in tqdm(scenarios, desc="debris spray"):
    last = sorted((RUNS / s["name"]).glob("impact.0*.h5"))[-1]
    d = sc.read_h5(last, CONVERTER, fields=("x", "v", "m", "material_type", "time"))
    cloud, foot = sf.debris_cloud(d, s, gaps, KNOBS)
    cloud.update({"name": s["name"], "dp_over_t": s["diameter"] / s["thickness"], "projectile_mass_kg": s["mass"], "film_areal_kg_m2": materials[s["film"]]["rho0_kgm3"] * s["thickness"]})
    spray_rows.append(cloud)
    for f in foot or []:
        foot_rows.append({"name": s["name"], **f, "areal_over_film": f["areal_kg_m2"] / cloud["film_areal_kg_m2"]})
    print(f"[film spray] {s['name']}: debris {cloud['debris_mass_kg']:.3e} kg ({cloud.get('projectile_mass_frac', 0):.0%} projectile); speed p50/p90 {cloud.get('speed_p50_ms', 0):.0f}/{cloud.get('speed_p90_ms', 0):.0f} m/s; "
          f"cone half-angle p50/p90 {cloud.get('angle_p50_deg', 0):.1f}/{cloud.get('angle_p90_deg', 0):.1f} deg", flush=True)
spray, footprint = pd.DataFrame(spray_rows), pd.DataFrame(foot_rows)
spray.to_csv(TABLES / "debris_spray.csv", index=False)
footprint.to_csv(TABLES / "debris_footprint.csv", index=False)
figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for name, group in footprint.groupby("name", sort=False):
    axes[0].plot(group.gap_m * 100, group.r90_m * 100, marker="o", label=name)
    axes[1].plot(group.gap_m * 100, group.areal_over_film, marker="o", label=name)
axes[0].set_xlabel("layer gap cm")
axes[0].set_ylabel("radius holding 90% of the debris mass, cm")
axes[1].set_xlabel("layer gap cm")
axes[1].set_ylabel("debris areal mass over the film's own")
axes[1].set_yscale("log")
axes[0].legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "debris_spray.png", dpi=110)
(FIGURES / "debris_spray.sidecar.json").write_text(json.dumps({"gaps_m": gaps, "spray": spray.to_dict(orient="records"), "footprint": footprint.to_dict(orient="records")}, indent=2, default=float))
print(f"[film figure] wrote {FIGURES / 'debris_spray.png'}", flush=True)
display(spray.round(4))
display(footprint.round(6))
plt.show()

# %% [markdown]
# ## 7. Cost, Gates & Summary
# Tabulate the GPU cost, evaluate the gates, plot the compute use and write the summary.

# %% [markdown]
# ### 7.1 GPU Cost & Gates
# Energy conservation and settling for every run, agreement with each laboratory dataset, and resolution convergence.

# %%
# Tabulate the cost and evaluate the gates.
cost = pd.DataFrame(records.values())
cost["elapsed_s"] = [sc.case_wall_s(RUNS / r["name"], r) for r in records.values()]
cost["steps"] = cost.steps_accepted + cost.steps_rejected
cost["particle_steps_per_s"] = cost.particles * cost.steps / cost.elapsed_s
cost.to_csv(TABLES / "gpu_cost.csv", index=False)
pd.DataFrame(heartbeat_rows).to_csv(TABLES / "heartbeats.csv", index=False)
print(f"[film cost] runs={len(cost)} total GPU wall {cost.elapsed_s.sum() / 3600:.2f} h", flush=True)
display(cost[["name", "particles", "steps", "elapsed_s", "particle_steps_per_s", "energy_drift", "job"]].round(4))
gate_rows = [{"gate": f"{r['name']} energy drift", "value": abs(r["energy_drift"]), "tolerance": ENERGY_TOL} for r in records.values()]
gate_rows += [{"gate": f"{r.name} hole change over the last {PLATEAU_DUMPS} dumps", "value": r.settle_change, "tolerance": PLATEAU_TOL} for r in comp.itertuples()]
gate_rows += [{"gate": f"{r.name} against {r.laboratory}", "value": abs(r.rel_error), "tolerance": KENT_TOL if r.laboratory == "Kent" else NK_TOL} for r in comp.itertuples()]
gate_rows += [{"gate": f"hole change between the two finest spacings at ratio {ratio:g}", "value": resolution_change if np.isfinite(resolution_change) else float("inf"), "tolerance": RESOLUTION_TOL}]
gates = pd.DataFrame(gate_rows)
gates["pass"] = gates.value <= gates.tolerance
gates.to_csv(TABLES / "gates.csv", index=False)
print(f"[film gates] passed {int(gates['pass'].sum())} of {len(gates)}", flush=True)
display(gates.round(5))

# %% [markdown]
# ### 7.2 Compute Usage & Summary
# Plot CPU, memory, device utilization, device memory, disk and network over the run, shaded by phase, and print the summary.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
print("[film compute] stopping the sampler and drawing the compute figure", flush=True)
compute = sampler.stop()
sampler.write(OUTPUT_ROOT / "compute.parquet")
compute["minutes"] = compute.elapsed_s / 60
figure, axes = plt.subplots(6, 1, figsize=(11, 12), sharex=True)
series_cols = (("cpu_pct", "host CPU percent"), ("ram_used_gib", "host RAM GiB"), ("gpu_util_pct", "device util percent"), ("gpu_mem_mib", "device memory MiB"), ("disk_write_mib", "disk written MiB"), ("net_recv_mib", "network received MiB"))
for axis, (column, label) in zip(axes, series_cols, strict=True):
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
summary = {"runs": list(records), "gates_passed": int(gates["pass"].sum()), "gates": len(gates), "comparison": comp.to_dict(orient="records"), "resolution_change": resolution_change,
           "video": str(video), "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT)}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"[sph_perforation_v1 done] runs={len(records)} gates={summary['gates_passed']}/{summary['gates']} resolution change={resolution_change:.2%} elapsed={summary['elapsed_s']}s", flush=True)
plt.show()
