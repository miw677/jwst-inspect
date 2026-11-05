# %% [markdown]
# # 1. Sunshield Tear & Rip-Stop Arrest
# Model tearing of the Kapton sunshield membrane with bond-based peridynamics on the GPU in NVIDIA Warp: verify crack initiation against Griffith, hold the largest recorded deployment tear at the design membrane stress, and measure how much a doubled-thickness rip-stop strip raises the snag force a growing tear needs.
#
# ## Contents
# - [1. Sunshield Tear & Rip-Stop Arrest](#1-sunshield-tear--rip-stop-arrest)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Inputs](#3-inputs)
# - [4. Griffith Verification](#4-griffith-verification)
# - [5. Design Tension](#5-design-tension)
# - [6. Rip-Stop Arrest](#6-rip-stop-arrest)
# - [7. Gaps, Gates & Summary](#7-gaps-gates--summary)
#
# **Goal:** decide from sourced film properties whether a sunshield tear grows under the on-orbit membrane stress, and whether the rip-stop grid arrests a tear driven by a local snag, before tears enter the fault pack.
# **Deliverables:** initiation against Griffith over a spacing ladder, crack length under the design stress at ambient and temperature-extreme brackets, snag force against tear length with and without strips, damage maps, a tear video, GPU cost and a compute plot.
# **Acceptance:** initiation within the stated tolerance of Griffith and converging, no growth at the design stress, and a strip that raises the force to pass it; every result is stated with its numbers whether or not it agrees.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
import ast  # matched fact values
import json  # sidecars and the summary
import os  # documented knobs
import subprocess  # device query and ffmpeg
import sys  # interpreter version
import time  # elapsed time
from pathlib import Path  # artifact paths

import matplotlib.pyplot as plt  # curves, maps and frames
import numpy as np  # host arrays
import pandas as pd  # tables
import psutil  # host resources
import warp as wp  # GPU peridynamics kernels
from IPython.display import Video, display  # tables and the video
from tqdm.auto import tqdm  # loop progress

from dtlib import damage_sources as ds  # fact numbers
from dtlib import pd_membrane as pm  # the peridynamic membrane
from dtlib import telemetry  # background compute sampler

wp.init()
print(f"[tear imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} warp={wp.__version__} pd_membrane={pm.__file__}", flush=True)
print(f"[tear imports] warp CUDA devices visible: {wp.get_cuda_device_count()}; damage_sources={ds.__file__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# The solver knobs come from `pd_membrane`; the case geometry and gate knobs follow. The strip widths are a bracket because NASA gives the rip-stop construction but not the strip width.

# %%
# Resolve the parameters and the output tree.
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
SOURCES_ATTEMPT = Path(os.environ["DT_DAMAGE_SOURCES_ATTEMPT"])  # catalog v4, with the DuPont tear and NASA rip-stop facts
MATERIALS_ATTEMPT = Path(os.environ["DT_SPH_MATERIALS_ATTEMPT"])  # the polyimide density
KNOBS = pm.pd_knobs(RUN_MODE)
CASE_SPACING = float(os.environ.get("DT_PD_CASE_SPACING_MM", "2.5" if RUN_MODE == "full" else "5")) * 1e-3  # spacing of the design-tension and arrest cases
STRIP_X = float(os.environ.get("DT_PD_STRIP_X_M", "0.15"))  # strip centre distance from the tear centre in the arrest cases
STRIP_WIDTHS = [float(v) * 1e-2 for v in os.environ.get("DT_PD_STRIP_WIDTHS_CM", "1:2:4" if RUN_MODE == "full" else "2").split(":")]  # bracket, the width is unsourced
SNAG_MAX = float(os.environ.get("DT_PD_SNAG_MAX_N", "200"))
SNAG_RAMP, SNAG_HOLD = float(os.environ.get("DT_PD_SNAG_RAMP_CROSSINGS", "10")), float(os.environ.get("DT_PD_SNAG_HOLD_CROSSINGS", "80" if RUN_MODE == "full" else "30"))
GRIFFITH_DRIVE = float(os.environ.get("DT_PD_GRIFFITH_DRIVE", "2.0"))  # the Griffith ramp ends at this multiple of the Griffith stress
FRAME_EVERY = int(os.environ.get("DT_PD_FRAME_EVERY", "1500"))
VIDEO_FPS = int(os.environ.get("DT_SPH_VIDEO_FPS", "8"))
GRIFFITH_TOL = float(os.environ.get("DT_GATE_GRIFFITH_TOL", "0.10"))
PD_RESOLUTION = float(os.environ.get("DT_GATE_PD_RESOLUTION", "0.02"))
POLL_S = float(os.environ.get("DT_SOURCES_POLL_S", "5"))
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
TABLES, FIGURES, MEDIA = (OUTPUT_ROOT / name for name in ("tables", "figures", "media"))
for folder in tqdm((TABLES, FIGURES, MEDIA), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
print(f"[tear params] run_mode={RUN_MODE} attempt={ATTEMPT_ROOT} sources={SOURCES_ATTEMPT.name} materials={MATERIALS_ATTEMPT.name}", flush=True)
print(f"[tear params] knobs={KNOBS} case spacing {CASE_SPACING * 1e3} mm strips at {STRIP_X} m widths {STRIP_WIDTHS} m snag to {SNAG_MAX} N; gates Griffith {GRIFFITH_TOL} resolution {PD_RESOLUTION}", flush=True)

# %% [markdown]
# ### 2.3 Device & Compute Sampler
# Assert the scheduled GPU and start sampling CPU, memory, device, disk and network.

# %%
# Check the allocation and start the sampler.
device = wp.get_device("cuda:0")
smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
print(f"[tear device] job={os.environ.get('SLURM_JOB_ID', 'absent')} device={device.name} sm_{device.arch} vram_gib={device.total_memory / 2**30:.1f} smi='{smi}'", flush=True)
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("inputs")
print(f"[tear compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ## 3. Inputs
# Read every film value from its document: the DuPont tear, modulus and Poisson ratio, the NGST Kapton E moduli and initial tear at the temperature extremes, the design stress, the film thickness, the largest recorded tear and the rip-stop construction.

# %%
# Read the film values and derive the tear energy.
facts = pd.read_csv(SOURCES_ATTEMPT / "outputs/tables/facts.csv")


def fact(source, name):
    """Numeric values of one matched fact."""
    return [ds.number(v) for v in ast.literal_eval(facts[(facts.source_id == source) & (facts.fact == name)]["values"].iloc[0])]


elmendorf_n, graves = fact("dupont_kapton_summary", "elmendorf_25um_n")[0], fact("ngst_films_2001", "kapton_e_tear_n")
e_hn, poisson = fact("dupont_kapton_summary", "modulus_gpa")[0] * 1e9, fact("dupont_kapton_summary", "poisson")[0]
e_cold, e_hot = fact("ngst_films_2001", "kapton_e_cold")[1] * 1e6, fact("ngst_films_2001", "kapton_e_hot")[1] * 1e6
thickness = fact("nasa_sunshield", "layers25_mm")[0] * 1e-3
sigma_design = fact("fellini_2008", "average_stress")[1] * 1e3
a = fact("spacenews_2018", "largest_tear_cm")[0] * 1e-2 / 2
ripstop_ft = fact("nasa_webb_sunshield_page", "ripstop_strips_ft")[0]
rho = json.loads((MATERIALS_ATTEMPT / "outputs/materials.json").read_text())["polyimide"]["rho0_kgm3"]
g_ambient = 2 * elmendorf_n / thickness  # trouser-tear relation G = 2F/t
# the temperature extremes scale the ambient tear energy by the NGST initial-tear ratios at -184 C and 127 C, a stated bracket since no propagating tear is published there
conditions = pd.DataFrame([{"condition": "ambient (Kapton HN, 23 C)", "e_pa": e_hn, "g_jm2": g_ambient, "route": "DuPont modulus and Elmendorf tear"},
                           {"condition": "cold (Kapton E, low test temperature)", "e_pa": e_cold, "g_jm2": g_ambient * graves[2] / graves[0], "route": "NGST Table 2 modulus; tear scaled by the -184 C / 22 C initial-tear ratio"},
                           {"condition": "hot (Kapton E, high test temperature)", "e_pa": e_hot, "g_jm2": g_ambient * graves[1] / graves[0], "route": "NGST Table 2 modulus; tear scaled by the 127 C / 22 C initial-tear ratio"}])
conditions["griffith_pa"] = np.sqrt(conditions.e_pa * conditions.g_jm2 / (np.pi * a))
conditions["margin_over_design"] = conditions.griffith_pa / sigma_design
conditions["critical_half_length_m"] = conditions.e_pa * conditions.g_jm2 / (np.pi * sigma_design**2)
conditions.to_csv(TABLES / "conditions.csv", index=False)
print(f"[tear facts] Elmendorf {elmendorf_n} N on {thickness * 1e6:.0f} um -> G {g_ambient:.0f} J/m2; Poisson {poisson} (bond-based peridynamics fixes 1/3); design stress {sigma_design / 1e3:.1f} kPa; largest tear {2 * a * 100:.0f} cm; rip-stops every {ripstop_ft:g} ft; rho {rho:.0f} kg/m3", flush=True)
display(conditions)

# %% [markdown]
# ## 4. Griffith Verification
# A slit of the largest recorded tear length in a square sheet twenty half-lengths across, under an imposed equibiaxial strain ramped past the Griffith stress; the first extension of the slit is the initiation stress.

# %%
# Run the Griffith ladder.
sampler.set_phase("griffith")
sigma_c = float(conditions.griffith_pa.iloc[0])
grif_rows, grif_hist = [], {}
for h in tqdm([v * 1e-3 for v in KNOBS["spacings_mm"]], desc="Griffith ladder"):
    t0 = time.perf_counter()
    sheet = pm.Sheet(KNOBS["width_over_a"] * a, h, KNOBS["horizon_m"], a)
    hist, info = sheet.run(e_hn, rho, thickness, g_ambient, GRIFFITH_DRIVE * sigma_c * (1 - 1 / 3) / e_hn, KNOBS)
    hist = pd.DataFrame(hist)
    initial = float(hist.crack_half_m.iloc[0])
    first = hist[hist.crack_half_m > initial + 1e-9]
    onset = float(first.stress_pa.iloc[0]) if len(first) else float("nan")
    grif_hist[h] = hist
    grif_rows.append({"spacing_mm": h * 1e3, "nodes": info["nodes"], "steps": info["steps"], "initiation_pa": onset, "ratio": onset / sigma_c, "wall_s": time.perf_counter() - t0})
    print(f"[tear griffith] spacing {h * 1e3} mm: {info['nodes']} nodes, {info['steps']} steps, first extension {onset / 1e6:.2f} MPa = {onset / sigma_c:.3f} x Griffith {sigma_c / 1e6:.2f} MPa; wall {grif_rows[-1]['wall_s']:.0f} s", flush=True)
griffith = pd.DataFrame(grif_rows)
griffith.to_csv(TABLES / "griffith.csv", index=False)
figure, axis = plt.subplots(figsize=(8, 4.5))
for h, hist in grif_hist.items():
    axis.plot(hist.stress_pa / 1e6, hist.crack_half_m * 100, label=f"{h * 1e3:g} mm spacing")
axis.axvline(sigma_c / 1e6, color="#76b900", ls="--", label="Griffith")
axis.set_xlabel("equibiaxial stress MPa")
axis.set_ylabel("tear half-length cm")
axis.legend(fontsize=8)
figure.tight_layout()
figure.savefig(FIGURES / "griffith.png", dpi=110)
(FIGURES / "griffith.sidecar.json").write_text(griffith.to_json(orient="records", indent=2))
print(f"[tear figure] wrote {FIGURES / 'griffith.png'}", flush=True)
display(griffith.round(4))
plt.show()

# %% [markdown]
# ## 5. Design Tension
# Hold the largest recorded tear under the design membrane stress, applied as an edge tension, at the ambient and temperature-extreme brackets, and measure any growth.

# %%
# Run the design-tension cases.
sampler.set_phase("design")
design_rows = []
for c in tqdm(conditions.itertuples(), total=len(conditions), desc="design tension"):
    sheet = pm.Sheet(KNOBS["width_over_a"] * a, CASE_SPACING, KNOBS["horizon_m"], a, loading="traction")
    hist, info = sheet.run(c.e_pa, rho, thickness, c.g_jm2, sigma_design * (1 - 1 / 3) / c.e_pa, KNOBS)
    hist = pd.DataFrame(hist)
    design_rows.append({"condition": c.condition, "griffith_margin": c.margin_over_design, "initial_half_m": float(hist.crack_half_m.iloc[0]), "final_half_m": float(hist.crack_half_m.iloc[-1]),
                        "growth_m": float(hist.crack_half_m.iloc[-1] - hist.crack_half_m.iloc[0])})
    print(f"[tear design] {c.condition}: Griffith stress {c.griffith_pa / 1e6:.2f} MPa = {c.margin_over_design:.0f} x design; tear half-length {design_rows[-1]['initial_half_m']:.4f} -> {design_rows[-1]['final_half_m']:.4f} m", flush=True)
design = pd.DataFrame(design_rows)
design.to_csv(TABLES / "design_tension.csv", index=False)
display(design.round(5))

# %% [markdown]
# ## 6. Rip-Stop Arrest
# At the design tension, a snag spread along the central half of the tear pulls its faces apart with a force ramped from zero; the force at which the tear reaches and passes a doubled-thickness strip is compared with plain film.

# %% [markdown]
# ### 6.1 Snag Runs
# NASA describes the rip-stops as strips of the membrane material thermally spot-bonded to the parent film, so a strip is modelled as a band of doubled thickness; its width is swept.

# %%
# Run the snag cases.
sampler.set_phase("arrest")
knobs_snag = {**KNOBS, "ramp_crossings": SNAG_RAMP, "hold_crossings": SNAG_HOLD}
kc = np.sqrt(e_hn * g_ambient)
snag_estimate = kc * thickness * np.sqrt(np.pi * a)
arrest_rows, snag_hist, frames_kept, damage_maps = [], {}, None, {}
for width in tqdm([0.0, *STRIP_WIDTHS], desc="snag cases"):
    strips = ((STRIP_X, width), (-STRIP_X, width)) if width else ()
    sheet = pm.Sheet(KNOBS["width_over_a"] * a, CASE_SPACING, KNOBS["horizon_m"], a, strips=strips, loading="traction")
    keep = width == (STRIP_WIDTHS[len(STRIP_WIDTHS) // 2] if STRIP_WIDTHS else 0.0)
    hist, info = sheet.run(e_hn, rho, thickness, g_ambient, sigma_design * (1 - 1 / 3) / e_hn, knobs_snag, frames_every=FRAME_EVERY if keep else None, snag_max_n=SNAG_MAX)
    hist = pd.DataFrame(hist)
    snag_hist[width], damage_maps[width] = hist, sheet.damage()
    if keep:
        frames_kept = (width, info["frames"])
    row = {"strip_width_m": width}
    for label, xs in (("start", a + 1e-9), ("to_strip", STRIP_X - width / 2), ("past_strip", STRIP_X + width / 2 + CASE_SPACING)):
        past = hist[hist.crack_half_m > xs]
        row[f"snag_{label}_n"] = float(past.snag_n.iloc[0]) if len(past) else float("nan")
    arrest_rows.append(row)
    print(f"[tear arrest] strip {width * 100:g} cm: snag {row['snag_start_n']:.1f} N to start (estimate {snag_estimate:.1f} N), {row['snag_to_strip_n']:.1f} N to reach the strip line, {row['snag_past_strip_n']:.1f} N to pass it", flush=True)
arrest = pd.DataFrame(arrest_rows)
plain = float(arrest.snag_past_strip_n.iloc[0])
arrest["extra_force_frac"] = arrest.snag_past_strip_n / plain - 1
arrest.to_csv(TABLES / "arrest.csv", index=False)
display(arrest.round(3))

# %% [markdown]
# ### 6.2 Snag Force & Damage Maps
# The curves show tear half-length against snag force; the maps show the broken-bond fraction at the end of each run with the strips shaded.

# %%
# Draw the snag curves and the damage maps.
print(f"[tear figure] snag curves and damage maps for {len(snag_hist)} cases", flush=True)
figure, axes = plt.subplots(1, 1 + len(damage_maps), figsize=(5 + 3.6 * len(damage_maps), 4))
for width, hist in snag_hist.items():
    axes[0].plot(hist.snag_n, hist.crack_half_m * 100, label=f"strip {width * 100:g} cm" if width else "plain film")
axes[0].axhline(STRIP_X * 100, color="#76b900", ls=":", label="strip centre")
axes[0].set_xlabel("snag force N")
axes[0].set_ylabel("tear half-length cm")
axes[0].legend(fontsize=7)
half = KNOBS["width_over_a"] * a / 2
for axis, (width, dmg) in zip(axes[1:], damage_maps.items(), strict=True):
    axis.imshow(dmg, origin="lower", extent=[-half, half, -half, half], cmap="magma", vmin=0, vmax=0.6)
    for xs in ((STRIP_X, -STRIP_X) if width else ()):
        axis.axvspan(xs - width / 2, xs + width / 2, color="#76b900", alpha=0.3)
    axis.set_title(f"strip {width * 100:g} cm" if width else "plain film", fontsize=9)
    print(f"[tear figure] {('strip %g cm' % (width * 100)) if width else 'plain film'}: {int((dmg > KNOBS['damage_onset']).sum())} cracked nodes", flush=True)
figure.tight_layout()
figure.savefig(FIGURES / "arrest.png", dpi=110)
(FIGURES / "arrest.sidecar.json").write_text(arrest.to_json(orient="records", indent=2))
print(f"[tear figure] wrote {FIGURES / 'arrest.png'}", flush=True)
plt.show()

# %% [markdown]
# ### 6.3 Tear Video
# Render the broken-bond field over the run of the middle strip width: the tear opening under the snag, reaching the strips and stopping until the force rises.

# %%
# Render the frames and encode the video.
width_v, frames = frames_kept
frame_dir = MEDIA / f"tear_strip{width_v * 100:g}cm_frames"
frame_dir.mkdir(parents=True, exist_ok=True)
hist_v = snag_hist[width_v]
for i, (t_s, _stress, dmg) in enumerate(tqdm(frames, desc="frames")):
    snag_now = float(np.interp(t_s, hist_v.time_s, hist_v.snag_n))
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(dmg, origin="lower", extent=[-half, half, -half, half], cmap="magma", vmin=0, vmax=0.6)
    for xs in (STRIP_X, -STRIP_X):
        ax.axvspan(xs - width_v / 2, xs + width_v / 2, color="#76b900", alpha=0.3)
    ax.set_title(f"t = {t_s * 1e3:.2f} ms, snag {snag_now:.0f} N, design tension {sigma_design / 1e3:.0f} kPa", fontsize=9)
    ax.set_xlabel("x m")
    fig.savefig(frame_dir / f"frame_{i:04d}.png", dpi=90)
    plt.close(fig)
video = MEDIA / f"tear_strip{width_v * 100:g}cm.mp4"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(VIDEO_FPS), "-i", str(frame_dir / "frame_%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(video)], check=True)
print(f"[tear video] wrote {video} ({video.stat().st_size} bytes, {len(frames)} frames)", flush=True)
display(Video(str(video), embed=True, width=560))

# %% [markdown]
# ## 7. Gaps, Gates & Summary
# Record what the inputs do not settle, evaluate the gates, plot the compute use and write the summary.

# %% [markdown]
# ### 7.1 Gaps & Gates
# Initiation against Griffith and its convergence, no growth at the design stress, the snag initiation against its estimate, and the extra force each strip demands.

# %%
# Record the gaps and evaluate the gates.
gaps = pd.DataFrame([
    {"item": "tear energy", "finding": "DuPont publishes the Elmendorf propagating tear for Kapton HN, not Kapton E; it is a mode III value converted by G = 2F/t", "consequence": "in-plane tearing of Kapton E uses the HN value as its proxy"},
    {"item": "temperature extremes", "finding": "no propagating tear is published at the operating extremes; the NGST initial-tear ratios scale the ambient value", "consequence": "the cold and hot cases are a bracket"},
    {"item": "rip-stop width and bonding", "finding": "NASA gives strips of membrane material spot-bonded about every 6 ft, but no strip width or bond pattern", "consequence": "the strip is a doubled-thickness band and its width is swept"},
    {"item": "Poisson ratio", "finding": f"bond-based peridynamics fixes 1/3; DuPont gives {poisson}", "consequence": "the difference is carried, not corrected"}])
gaps.to_csv(TABLES / "gaps.csv", index=False)
finest = griffith.sort_values("spacing_mm").iloc[:2]
gate_rows = [{"gate": "initiation against Griffith at the finest spacing", "value": abs(float(finest.ratio.iloc[0]) - 1), "tolerance": GRIFFITH_TOL},
             {"gate": "initiation change between the two finest spacings", "value": abs(float(finest.ratio.iloc[0] / finest.ratio.iloc[1]) - 1) if len(finest) > 1 else float("inf"), "tolerance": PD_RESOLUTION},
             {"gate": "snag initiation against the point-pair estimate", "value": abs(float(arrest.snag_start_n.iloc[0]) / snag_estimate - 1), "tolerance": GRIFFITH_TOL}]
gate_rows += [{"gate": f"tear growth at the design stress, {r.condition} (m)", "value": r.growth_m, "tolerance": CASE_SPACING} for r in design.itertuples()]
gate_rows += [{"gate": f"plain-film over strip force to pass, strip {r.strip_width_m * 100:g} cm", "value": plain / r.snag_past_strip_n, "tolerance": 1.0 - 1e-9} for r in arrest.iloc[1:].itertuples()]
gates = pd.DataFrame(gate_rows)
gates["pass"] = gates.value <= gates.tolerance
gates.to_csv(TABLES / "gates.csv", index=False)
print(f"[tear gates] passed {int(gates['pass'].sum())} of {len(gates)}", flush=True)
display(gaps)
display(gates.round(5))

# %% [markdown]
# ### 7.2 Compute Usage & Summary
# Plot CPU, memory, device utilization, device memory, disk and network over the run, shaded by phase, and print the summary.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
print("[tear compute] stopping the sampler and drawing the compute figure", flush=True)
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
summary = {"gates_passed": int(gates["pass"].sum()), "gates": len(gates), "griffith": griffith.to_dict(orient="records"), "design": design.to_dict(orient="records"),
           "arrest": arrest.to_dict(orient="records"), "video": str(video), "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT)}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"[pd_tear_v1 done] gates={summary['gates_passed']}/{summary['gates']} elapsed={summary['elapsed_s']}s", flush=True)
plt.show()
