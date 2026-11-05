# %% [markdown]
# # 1. Sunshield Tear Energy Map
# Map each micrometeoroid impact-energy band of registry v3 to the tear it leaves in sunshield layer 1: take the through-hole each band's perforation run measured as the starting flaw, bound it by a slit of the same length, and ask with linear-elastic fracture and with the bond-based peridynamic membrane on the GPU in NVIDIA Warp whether that flaw grows under the on-orbit membrane stress.
#
# ## Contents
# - [1. Sunshield Tear Energy Map](#1-sunshield-tear-energy-map)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Inputs](#3-inputs)
# - [4. Fracture Margins](#4-fracture-margins)
# - [5. Griffith At The Flaw Scale](#5-griffith-at-the-flaw-scale)
# - [6. Design Tension](#6-design-tension)
# - [7. Energy To Tear Map](#7-energy-to-tear-map)
# - [8. Gaps, Gates & Summary](#8-gaps-gates--summary)
#
# **Goal:** close registry v3's tear gap, "no run maps an impact energy band to a propagated tear length yet", with a measured map from impact energy to tear length.
# **Deliverables:** the flaw per band and percentile, the fracture margin of each flaw at ambient and the temperature-extreme brackets, peridynamic initiation against Griffith at the flaw scale, the flaw length after a hold at the design stress, the energy-to-tear table, figures with sidecars and a compute plot.
# **Acceptance:** peridynamic initiation within the stated tolerance of Griffith at the flaw scale and converging, every band and percentile mapped at every bracket, and every result stated with its numbers whether a tear grows or not.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU, record its memory-integrity state and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
import ast  # matched fact values
import json  # sidecars and the summary
import os  # documented knobs
import subprocess  # device and memory-integrity query
import sys  # interpreter version
import time  # elapsed time
from pathlib import Path  # artifact paths

import matplotlib.pyplot as plt  # curves and the map
import numpy as np  # host arrays
import pandas as pd  # tables
import psutil  # host resources
import warp as wp  # GPU peridynamics kernels
import yaml  # the band energies
from IPython.display import display  # tables
from tqdm.auto import tqdm  # loop progress

from dtlib import damage_sources as ds  # fact numbers
from dtlib import pd_membrane as pm  # the peridynamic membrane
from dtlib import telemetry  # background compute sampler

wp.init()
print(f"[tearmap imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} warp={wp.__version__} pd_membrane={pm.__file__}", flush=True)
print(f"[tearmap imports] warp CUDA devices visible: {wp.get_cuda_device_count()}; damage_sources={ds.__file__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every input attempt, ladder and tolerance is a knob; the lattice spacing is a fraction of each flaw's half-length so every flaw is resolved alike.

# %%
# Resolve the parameters and the output tree.
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
PACKAGE = Path(os.environ.get("DT_PACKAGE_ROOT", Path.cwd()))
SOURCES_ATTEMPT = Path(os.environ["DT_DAMAGE_SOURCES_ATTEMPT"])  # catalog with the DuPont, NGST, NASA and Fellini facts
MATERIALS_ATTEMPT = Path(os.environ["DT_SPH_MATERIALS_ATTEMPT"])  # the polyimide density
PERFORATION_ATTEMPT = Path(os.environ["DT_PERFORATION_ATTEMPT"])  # the perforation scenes' run of record with the hole per band and percentile
SEVERITY_FILE = PACKAGE / os.environ.get("DT_IMPACT_SEVERITY", "config/targets/jwst/impact_severity_v3.yaml")
KNOBS = pm.pd_knobs(RUN_MODE)
LADDER_DIVISORS = [float(v) for v in os.environ.get("DT_TEARMAP_LADDER_DIVISORS", "4,8,16" if RUN_MODE == "full" else "4").split(",")]  # flaw half-length over lattice spacing
CASE_DIVISOR = float(os.environ.get("DT_TEARMAP_CASE_DIVISOR", "16" if RUN_MODE == "full" else "4"))  # spacing of the design-tension cases, as a divisor of the half-length
LADDER_FLAWS = os.environ.get("DT_TEARMAP_LADDER_FLAWS", "smallest,largest").split(",")  # the flaws the Griffith ladder runs on
CONDITIONS = os.environ.get("DT_TEARMAP_CONDITIONS", "ambient,cold,hot" if RUN_MODE == "full" else "ambient").split(",")
GRIFFITH_DRIVE = float(os.environ.get("DT_PD_GRIFFITH_DRIVE", "2.0"))  # the Griffith ramp ends at this multiple of the Griffith stress
GRIFFITH_TOL = float(os.environ.get("DT_GATE_GRIFFITH_TOL", "0.10"))
PD_RESOLUTION = float(os.environ.get("DT_GATE_PD_RESOLUTION", "0.02"))
POLL_S = float(os.environ.get("DT_SOURCES_POLL_S", "5"))
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
TABLES, FIGURES = (OUTPUT_ROOT / name for name in ("tables", "figures"))
for folder in tqdm((TABLES, FIGURES), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
print(f"[tearmap params] run_mode={RUN_MODE} seed={SEED} attempt={ATTEMPT_ROOT} sources={SOURCES_ATTEMPT.name} materials={MATERIALS_ATTEMPT.name} perforation={PERFORATION_ATTEMPT.name} severity={SEVERITY_FILE}", flush=True)
print(f"[tearmap params] knobs={KNOBS} ladder a/h={LADDER_DIVISORS} on {LADDER_FLAWS} cases a/h={CASE_DIVISOR} conditions={CONDITIONS}; gates Griffith {GRIFFITH_TOL} resolution {PD_RESOLUTION}", flush=True)

# %% [markdown]
# ### 2.3 Device, Memory Integrity & Compute Sampler
# Assert the scheduled GPU, record its ECC state and start sampling CPU, memory, device, disk and network.

# %%
# Check the allocation, snapshot ECC and start the sampler.
ECC_QUERY = "uuid,name,memory.total,ecc.mode.current,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,remapped_rows.pending,remapped_rows.failure"


def ecc_snapshot() -> dict:
    """The granted card's identity and memory-integrity counters."""
    fields = [f.strip() for f in subprocess.run(["nvidia-smi", f"--query-gpu={ECC_QUERY}", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip().split(",")]
    return dict(zip(ECC_QUERY.split(","), fields, strict=True))


device = wp.get_device("cuda:0")
ecc_start = ecc_snapshot()
print(f"[tearmap device] job={os.environ.get('SLURM_JOB_ID', 'absent')} device={device.name} sm_{device.arch} vram_gib={device.total_memory / 2**30:.1f} ecc={ecc_start}", flush=True)
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("inputs")
print(f"[tearmap compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ## 3. Inputs
# Read the film values from their documents, the band energies from the impact severity table, and each band's measured hole from the perforation run.

# %% [markdown]
# ### 3.1 Film Values
# Layer 1 is the sun-facing film every perforation crosses; its tear energy comes from the DuPont propagating tear at its own thickness, and the temperature extremes scale it as the NGST initial-tear ratios do.

# %%
# Read the film values and build the three brackets.
facts = pd.read_csv(SOURCES_ATTEMPT / "outputs/tables/facts.csv")


def fact(source, name):
    """Numeric values of one matched fact."""
    return [ds.number(v) for v in ast.literal_eval(facts[(facts.source_id == source) & (facts.fact == name)]["values"].iloc[0])]


def fact_meaning(source, name):
    """The catalog's statement of what a fact's values are."""
    return str(facts[(facts.source_id == source) & (facts.fact == name)]["meaning"].iloc[0])


thickness = fact("nasa_sunshield", "layer1_mm")[0] * 1e-3
by_thickness, by_thickness_meaning = fact("dupont_kapton_summary", "elmendorf_by_thickness_n"), fact_meaning("dupont_kapton_summary", "elmendorf_by_thickness_n")
thickness_um = [float(v) for v in by_thickness_meaning.split(" at ")[1].replace(" um", "").replace(" and ", ", ").split(", ")]
if round(thickness * 1e6) not in [round(v) for v in thickness_um]:
    raise RuntimeError(f"no DuPont propagating tear at the layer 1 thickness {thickness * 1e6:.0f} um; the catalog gives {thickness_um} um")
elmendorf_n = by_thickness[[round(v) for v in thickness_um].index(round(thickness * 1e6))]
graves = fact("ngst_films_2001", "kapton_e_tear_n")
e_hn = fact("dupont_kapton_summary", "modulus_gpa")[0] * 1e9
e_cold, e_hot = fact("ngst_films_2001", "kapton_e_cold")[1] * 1e6, fact("ngst_films_2001", "kapton_e_hot")[1] * 1e6
failure_pa = [v * 6.894757e6 for v in fact("ngst_films_2001", "kapton_e_failure_stress_ksi")]
sigma_design = fact("fellini_2008", "average_stress")[1] * 1e3
rho = json.loads((MATERIALS_ATTEMPT / "outputs/materials.json").read_text())["polyimide"]["rho0_kgm3"]
g_ambient = 2 * elmendorf_n / thickness  # trouser-tear relation G = 2F/t
brackets = pd.DataFrame([
    {"condition": "ambient", "e_pa": e_hn, "g_jm2": g_ambient, "route": f"DuPont modulus and propagating tear {elmendorf_n} N at {thickness * 1e6:.0f} um"},
    {"condition": "cold", "e_pa": e_cold, "g_jm2": g_ambient * graves[2] / graves[0], "route": "NGST modulus at the low test temperature; tear scaled by the -184 C / 22 C initial-tear ratio"},
    {"condition": "hot", "e_pa": e_hot, "g_jm2": g_ambient * graves[1] / graves[0], "route": "NGST modulus at the high test temperature; tear scaled by the 127 C / 22 C initial-tear ratio"}])
brackets = brackets[brackets.condition.isin(CONDITIONS)].reset_index(drop=True)
brackets["failure_pa"] = min(failure_pa)  # the lowest Kapton E failure stress NGST reports (manipulated then irradiated)
brackets.to_csv(TABLES / "brackets.csv", index=False)
print(f"[tearmap film] layer 1 {thickness * 1e6:.0f} um; propagating tear {elmendorf_n} N -> G {g_ambient:.0f} J/m2; design stress {sigma_design / 1e3:.1f} kPa; Kapton E failure stress {min(failure_pa) / 1e6:.0f} to {max(failure_pa) / 1e6:.0f} MPa; rho {rho:.0f} kg/m3", flush=True)
display(brackets)

# %% [markdown]
# ### 3.2 Band Flaws
# Each band's energy comes from the impact severity table and each band's hole from the perforation scenes the release draws, at the median and the 90th percentile.

# %%
# Join the band energies with the measured holes.
bands = pd.DataFrame(yaml.safe_load(SEVERITY_FILE.read_text())["bands"])
scenes = pd.read_csv(PERFORATION_ATTEMPT / "outputs/tables/scenes.csv")
flaws = scenes[["band", "percentile", "hole_um"]].merge(bands[["id", "recurrence_years", "energy_j"]].rename(columns={"id": "band"}), on="band", how="left", validate="many_to_one")
if flaws.energy_j.isna().any() or len(flaws) != len(scenes):
    raise RuntimeError(f"a perforation band has no energy in {SEVERITY_FILE}: {flaws[flaws.energy_j.isna()].band.tolist()}")
flaws["slit_half_m"] = flaws.hole_um * 1e-6 / 2
flaws = flaws.sort_values(["energy_j", "percentile"]).reset_index(drop=True)
flaws.to_csv(TABLES / "flaws.csv", index=False)
print(f"[tearmap flaws] {len(flaws)} band-percentile flaws from {PERFORATION_ATTEMPT.name}: holes {flaws.hole_um.min():.0f} to {flaws.hole_um.max():.0f} um at {flaws.energy_j.min():.1f} to {flaws.energy_j.max():.1f} J", flush=True)
display(flaws)

# %% [markdown]
# ## 4. Fracture Margins
# A slit as long as the hole concentrates stress at least as much as the round hole does, so it bounds the hole from the unsafe side; its Griffith stress, capped by the film's failure stress, set against the design stress is the margin a band's flaw has before it tears.

# %%
# Compute the linear-elastic margins for every flaw and bracket.
sampler.set_phase("margins")
margins = flaws.merge(brackets, how="cross")
margins["griffith_pa"] = np.sqrt(margins.e_pa * margins.g_jm2 / (np.pi * margins.slit_half_m))
margins["initiation_pa"] = np.minimum(margins.griffith_pa, margins.failure_pa)
margins["margin_over_design"] = margins.initiation_pa / sigma_design
margins["critical_half_length_m"] = margins.e_pa * margins.g_jm2 / (np.pi * sigma_design**2)
margins.to_csv(TABLES / "margins.csv", index=False)
print(f"[tearmap margins] {len(margins)} flaw-bracket pairs: initiation {margins.initiation_pa.min() / 1e6:.1f} to {margins.initiation_pa.max() / 1e6:.1f} MPa against a design stress of {sigma_design / 1e3:.1f} kPa; smallest margin {margins.margin_over_design.min():.0f}; a slit grows at the design stress only past {margins.critical_half_length_m.min():.1f} m half-length", flush=True)
figure, axis = plt.subplots(figsize=(8, 4.5))
for name, group in margins.groupby("condition", sort=False):
    axis.loglog(group.energy_j, group.margin_over_design, "o-", label=name)
axis.axhline(1.0, color="#76b900", ls="--", label="tears at the design stress")
axis.set_xlabel("band impact energy J")
axis.set_ylabel("initiation stress over design stress")
axis.legend(fontsize=8)
figure.tight_layout()
figure.savefig(FIGURES / "margins.png", dpi=110)
(FIGURES / "margins.sidecar.json").write_text(margins[["band", "percentile", "energy_j", "hole_um", "condition", "griffith_pa", "initiation_pa", "margin_over_design"]].to_json(orient="records", indent=2))
print(f"[tearmap figure] wrote {FIGURES / 'margins.png'}", flush=True)
display(margins[["band", "percentile", "energy_j", "hole_um", "condition", "griffith_pa", "initiation_pa", "margin_over_design"]].round(3))
plt.show()

# %% [markdown]
# ## 5. Griffith At The Flaw Scale
# The peridynamic membrane was checked against Griffith on a 10 cm tear; check it again on the smallest and largest band flaws, a slit in a square sheet twenty half-lengths across under an equibiaxial strain ramped past the Griffith stress, over a spacing ladder tied to the flaw.

# %%
# Run the Griffith ladder on the flaw extremes.
sampler.set_phase("griffith")
pick = {"smallest": flaws.loc[flaws.hole_um.idxmin()], "largest": flaws.loc[flaws.hole_um.idxmax()]}
ambient = brackets[brackets.condition == "ambient"].iloc[0] if (brackets.condition == "ambient").any() else brackets.iloc[0]
grif_rows, grif_hist = [], {}
ladder = [(name, divisor) for name in LADDER_FLAWS for divisor in LADDER_DIVISORS]
for name, divisor in tqdm(ladder, desc="Griffith ladder"):
    flaw = pick[name]
    a = float(flaw.slit_half_m)
    sigma_c = float(np.sqrt(ambient.e_pa * ambient.g_jm2 / (np.pi * a)))
    t0 = time.perf_counter()
    sheet = pm.Sheet(KNOBS["width_over_a"] * a, a / divisor, KNOBS["horizon_m"], a)
    hist, info = sheet.run(ambient.e_pa, rho, thickness, ambient.g_jm2, GRIFFITH_DRIVE * sigma_c * (1 - 1 / 3) / ambient.e_pa, KNOBS)
    hist = pd.DataFrame(hist)
    initial = float(hist.crack_half_m.iloc[0])
    first = hist[hist.crack_half_m > initial + 1e-12]
    onset = float(first.stress_pa.iloc[0]) if len(first) else float("nan")
    grif_hist[(name, divisor)] = hist
    grif_rows.append({"flaw": name, "band": flaw.band, "percentile": flaw.percentile, "hole_um": flaw.hole_um, "a_over_spacing": divisor, "spacing_um": a / divisor * 1e6, "nodes": info["nodes"], "steps": info["steps"],
                      "griffith_pa": sigma_c, "initiation_pa": onset, "ratio": onset / sigma_c, "wall_s": time.perf_counter() - t0})
    print(f"[tearmap griffith] {name} flaw {flaw.hole_um:.0f} um, a/h {divisor:g} ({a / divisor * 1e6:.1f} um): {info['nodes']} nodes, {info['steps']} steps, first extension {onset / 1e6:.2f} MPa = {onset / sigma_c:.3f} x Griffith {sigma_c / 1e6:.2f} MPa; wall {grif_rows[-1]['wall_s']:.1f} s", flush=True)
griffith = pd.DataFrame(grif_rows)
griffith.to_csv(TABLES / "griffith.csv", index=False)
figure, axis = plt.subplots(figsize=(8, 4.5))
for (name, divisor), hist in grif_hist.items():
    sigma_c = float(griffith[(griffith.flaw == name) & (griffith.a_over_spacing == divisor)].griffith_pa.iloc[0])
    axis.plot(hist.stress_pa / sigma_c, hist.crack_half_m / hist.crack_half_m.iloc[0], label=f"{name} flaw, a/h {divisor:g}")
axis.axvline(1.0, color="#76b900", ls="--", label="Griffith")
axis.set_xlabel("equibiaxial stress over Griffith stress")
axis.set_ylabel("slit half-length over initial")
axis.legend(fontsize=8)
figure.tight_layout()
figure.savefig(FIGURES / "griffith.png", dpi=110)
(FIGURES / "griffith.sidecar.json").write_text(griffith.to_json(orient="records", indent=2))
print(f"[tearmap figure] wrote {FIGURES / 'griffith.png'}", flush=True)
display(griffith.round(4))
plt.show()

# %% [markdown]
# ## 6. Design Tension
# Hold every band's flaw under the design membrane stress, applied as an edge tension, at each bracket, and measure any growth.

# %%
# Run the design-tension cases for every flaw and bracket.
sampler.set_phase("design")
design_rows = []
cases = list(margins.itertuples())
for c in tqdm(cases, desc="design tension"):
    t0 = time.perf_counter()
    sheet = pm.Sheet(KNOBS["width_over_a"] * c.slit_half_m, c.slit_half_m / CASE_DIVISOR, KNOBS["horizon_m"], c.slit_half_m, loading="traction")
    hist, info = sheet.run(c.e_pa, rho, thickness, c.g_jm2, sigma_design * (1 - 1 / 3) / c.e_pa, KNOBS)
    hist = pd.DataFrame(hist)
    initial, final = float(hist.crack_half_m.iloc[0]), float(hist.crack_half_m.iloc[-1])
    design_rows.append({"band": c.band, "percentile": c.percentile, "energy_j": c.energy_j, "hole_um": c.hole_um, "condition": c.condition, "spacing_um": c.slit_half_m / CASE_DIVISOR * 1e6,
                        "initial_half_m": initial, "final_half_m": final, "growth_m": final - initial, "margin_over_design": c.margin_over_design, "wall_s": time.perf_counter() - t0})
    print(f"[tearmap design] {c.band} p{c.percentile:g} {c.condition}: slit half-length {initial * 1e6:.1f} -> {final * 1e6:.1f} um at {sigma_design / 1e3:.1f} kPa (margin {c.margin_over_design:.0f}); wall {design_rows[-1]['wall_s']:.1f} s", flush=True)
design = pd.DataFrame(design_rows)
design.to_csv(TABLES / "design_tension.csv", index=False)
display(design.round(6))

# %% [markdown]
# ## 7. Energy To Tear Map
# A flaw that does not grow at the design stress leaves a hole and no tear, so the propagated tear length of a band is the growth the hold measured; write the map registry v3 asks for.

# %%
# Write the energy-to-tear map and its figure.
sampler.set_phase("map")
lattice = design.spacing_um * 1e-6
energy_map = design.assign(tear_grows=design.growth_m > lattice, propagated_tear_length_m=np.where(design.growth_m > lattice, 2 * design.final_half_m, 0.0),
                           hole_m=design.hole_um * 1e-6)[["band", "percentile", "energy_j", "hole_um", "hole_m", "condition", "margin_over_design", "growth_m", "tear_grows", "propagated_tear_length_m"]]
energy_map.to_csv(TABLES / "energy_to_tear.csv", index=False)
growing = energy_map[energy_map.tear_grows]
print(f"[tearmap map] {len(energy_map)} rows over {energy_map.band.nunique()} bands, {energy_map.percentile.nunique()} percentiles and {energy_map.condition.nunique()} brackets; tears that grow at the design stress: {len(growing)}; smallest margin {energy_map.margin_over_design.min():.0f} at {energy_map.loc[energy_map.margin_over_design.idxmin(), 'band']} {energy_map.loc[energy_map.margin_over_design.idxmin(), 'condition']}", flush=True)
figure, axis = plt.subplots(figsize=(8, 4.5))
for name, group in energy_map.groupby("condition", sort=False):
    axis.semilogx(group.energy_j, group.hole_um / 1e3, "o", label=f"hole, {name}")
    axis.semilogx(group.energy_j, group.propagated_tear_length_m * 1e3, "x", label=f"propagated tear, {name}")
axis.set_xlabel("band impact energy J")
axis.set_ylabel("length mm")
axis.legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "energy_to_tear.png", dpi=110)
(FIGURES / "energy_to_tear.sidecar.json").write_text(energy_map.to_json(orient="records", indent=2))
print(f"[tearmap figure] wrote {FIGURES / 'energy_to_tear.png'}", flush=True)
display(energy_map.round(6))
plt.show()

# %% [markdown]
# ## 8. Gaps, Gates & Summary
# Record what the inputs do not settle, evaluate the gates, plot the compute use and write the summary.

# %% [markdown]
# ### 8.1 Gaps & Gates
# Initiation against Griffith at the flaw scale and its convergence, and a complete map.

# %%
# Record the gaps and evaluate the gates.
gaps = pd.DataFrame([
    {"item": "tear energy", "finding": "DuPont publishes the Elmendorf propagating tear for Kapton HN, not Kapton E; it is a mode III value converted by G = 2F/t", "consequence": "layer 1 uses the HN value at its own thickness as its proxy"},
    {"item": "temperature extremes", "finding": "no propagating tear is published at the operating extremes; the NGST initial-tear ratios scale the ambient value", "consequence": "the cold and hot cases are a bracket"},
    {"item": "flaw shape", "finding": "the perforation run measures a round through-hole; the map uses a slit as long as the hole", "consequence": "a slit concentrates stress at least as much as the hole, so the margin is a lower bound"},
    {"item": "dynamic loads", "finding": "only the static design stress is sourced; impact-driven dynamic tearing beyond the measured hole is inside the perforation run, not this map", "consequence": "the map covers growth of the hole under the on-orbit stress"},
    {"item": "Poisson ratio", "finding": "bond-based peridynamics fixes 1/3; DuPont gives 0.34", "consequence": "the difference is carried, not corrected"}])
gaps.to_csv(TABLES / "gaps.csv", index=False)
gate_rows = []
for name, group in tqdm(griffith.groupby("flaw", sort=False), desc="Griffith gates"):
    ordered = group.sort_values("a_over_spacing", ascending=False)
    print(f"[tearmap gate] {name} flaw: finest a/h {ordered.a_over_spacing.iloc[0]:g} ratio {ordered.ratio.iloc[0]:.4f}", flush=True)
    gate_rows.append({"gate": f"initiation against Griffith at the finest spacing, {name} flaw", "value": abs(float(ordered.ratio.iloc[0]) - 1), "tolerance": GRIFFITH_TOL})
    gate_rows.append({"gate": f"initiation change between the two finest spacings, {name} flaw", "value": abs(float(ordered.ratio.iloc[0] / ordered.ratio.iloc[1]) - 1) if len(ordered) > 1 else float("inf"), "tolerance": PD_RESOLUTION})
gate_rows.append({"gate": "band-percentile-bracket rows mapped over expected", "value": abs(len(energy_map) / (len(flaws) * len(brackets)) - 1), "tolerance": 0.0})
gates = pd.DataFrame(gate_rows)
gates["pass"] = gates.value <= gates.tolerance
gates.to_csv(TABLES / "gates.csv", index=False)
print(f"[tearmap gates] passed {int(gates['pass'].sum())} of {len(gates)}", flush=True)
display(gaps)
display(gates.round(5))

# %% [markdown]
# ### 8.2 Compute Usage & Summary
# Plot CPU, memory, device utilization, device memory, disk and network over the run, shaded by phase, record the card's ECC state again and print the summary.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
print("[tearmap compute] stopping the sampler and drawing the compute figure", flush=True)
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
ecc_end = ecc_snapshot()
clean = ecc_end["ecc.errors.uncorrected.volatile.total"] == ecc_start["ecc.errors.uncorrected.volatile.total"] and ecc_end["remapped_rows.pending"] == ecc_start["remapped_rows.pending"]
print(f"[tearmap ecc] start uncorrected {ecc_start['ecc.errors.uncorrected.volatile.total']} end {ecc_end['ecc.errors.uncorrected.volatile.total']}; corrected {ecc_start['ecc.errors.corrected.volatile.total']} -> {ecc_end['ecc.errors.corrected.volatile.total']}; clean memory {clean}", flush=True)
summary = {"run_mode": RUN_MODE, "gates_passed": int(gates["pass"].sum()), "gates": len(gates), "tears_that_grow": len(growing), "rows": len(energy_map),
           "smallest_margin": float(energy_map.margin_over_design.min()), "griffith": griffith.to_dict(orient="records"), "energy_to_tear": energy_map.to_dict(orient="records"),
           "ecc_start": ecc_start, "ecc_end": ecc_end, "clean_memory": clean, "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT)}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"[tear_energy_map_v1 done] gates={summary['gates_passed']}/{summary['gates']} tears_that_grow={summary['tears_that_grow']} smallest_margin={summary['smallest_margin']:.0f} elapsed={summary['elapsed_s']}s", flush=True)
plt.show()
