"""Figures of the thermal zoom sweep, drawn from its own tables and stored apparent-temperature windows: the confirmation margin of every site through every lens, the margin against pixel scale, the confirmed count against range and the thermal windows of the wide lens beside the zoom."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator

FAMILY = {"film_perforation": "perforation", "membrane_or_panel_tear": "tear", "micrometeoroid_crater": "crater"}
FAMILY_ORDER = ("membrane_or_panel_tear", "film_perforation", "micrometeoroid_crater")
GREEN, GREY, RED = "#3f8f00", "#8a8a8a", "#c0392b"


def _size_text(size_m: float) -> str:
    """A site size in millimetres, or micrometres below a hundredth of a millimetre."""
    return f"{size_m * 1e6:.1f} um" if size_m < 1e-5 else f"{size_m * 1e3:.3g} mm"


def site_order(sites: pd.DataFrame) -> pd.DataFrame:
    """Sites grouped by family in a fixed order and by size within each family, controls last."""
    order = {f: i for i, f in enumerate(FAMILY_ORDER)}
    return sites.assign(_f=sites["family_class"].map(order).fillna(len(order)), _c=sites["control"].astype(int)).sort_values(["_c", "_f", "characteristic_size_m"]).drop(columns=["_f", "_c"])


def margin_matrix(sweep: pd.DataFrame, sites: pd.DataFrame, lenses: pd.DataFrame, range_m: float) -> tuple[plt.Figure, dict]:
    """Every site against every lens at one range: the cell colour is the confirmation margin (change over threshold, log scale, threshold at the centre), confirmed cells outlined, each column labelled with its focal length and pixel scale."""
    at = sweep[np.isclose(sweep["range_m"], range_m)]
    rows = site_order(sites)
    cols = lenses.sort_values("focal_length_m")
    margin = np.full((len(rows), len(cols)), np.nan)
    confirmed = np.zeros_like(margin, dtype=bool)
    for i, key in enumerate(rows["anomaly_key"]):
        for j, lens in enumerate(cols["lens"]):
            hit = at[(at["anomaly_key"] == key) & (at["lens"] == lens)]
            if len(hit):
                margin[i, j] = float(hit["margin"].iloc[0])
                confirmed[i, j] = bool(hit["observable"].iloc[0])
    logm = np.log10(np.clip(margin, 1e-3, 1e3))
    fig, ax = plt.subplots(figsize=(2.0 + 1.35 * len(cols), 1.2 + 0.36 * len(rows)))
    image = ax.imshow(logm, cmap="RdYlGn", norm=TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3), aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            if np.isfinite(margin[i, j]):
                ax.text(j, i, f"{margin[i, j]:.2g}", ha="center", va="center", fontsize=7.5, color="black")
                if confirmed[i, j]:
                    ax.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, lw=1.8, ec="black"))
    pixel_mm = cols["ifov_rad"] * range_m * 1e3
    ax.set_xticks(range(len(cols)), [f"{f * 1e3:.1f} mm lens\n{p:.1f} mm/px" for f, p in zip(cols["focal_length_m"], pixel_mm, strict=True)], fontsize=8)
    ax.set_yticks(range(len(rows)), [f"{k}  {FAMILY.get(f, f)} {_size_text(s)}{'  (control)' if c else ''}" for k, f, s, c in zip(rows["anomaly_key"], rows["family_class"], rows["characteristic_size_m"], rows["control"], strict=True)], fontsize=8)
    ax.set_title(f"Thermal change over the pack's detection threshold at {range_m:g} m from each site (outlined: confirmed)", fontsize=10)
    bar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02, ticks=[-3, -2, -1, 0, 1, 2, 3])
    bar.ax.set_yticklabels(["0.001", "0.01", "0.1", "1 (threshold)", "10", "100", "1000"], fontsize=7)
    bar.set_label("margin, change over threshold", fontsize=8)
    fig.tight_layout()
    cells = [{"anomaly_key": k, "lens": lens, "margin": None if not np.isfinite(margin[i, j]) else float(margin[i, j]), "confirmed": bool(confirmed[i, j])} for i, k in enumerate(rows["anomaly_key"]) for j, lens in enumerate(cols["lens"])]
    return fig, {"range_m": range_m, "cells": cells, "pixel_mm": dict(zip(cols["lens"], pixel_mm.round(4).tolist(), strict=True))}


def margin_by_pixel(sweep: pd.DataFrame, sites: pd.DataFrame, range_m: float, families: tuple[str, ...]) -> tuple[plt.Figure, dict]:
    """The confirmation margin of each site of the named families against the thermal pixel scale at one range, one line per site, the detection threshold drawn at one."""
    at = sweep[np.isclose(sweep["range_m"], range_m) & sweep["family_class"].isin(families) & ~sweep["control"]]
    fig, axes = plt.subplots(1, len(families), figsize=(6.2 * len(families), 4.6), squeeze=False)
    lines = {}
    for ax, family in zip(axes[0], families, strict=True):
        part = at[at["family_class"] == family]
        cmap = plt.get_cmap("viridis", max(2, part["anomaly_key"].nunique()))
        for n, (key, group) in enumerate(part.sort_values("pixel_m").groupby("anomaly_key", sort=True)):
            size = float(sites.set_index("anomaly_key").loc[key, "characteristic_size_m"])
            ax.plot(group["pixel_m"] * 1e3, np.clip(group["margin"], 1e-4, None), marker="o", lw=1.4, color=cmap(n), label=f"{key} {_size_text(size)}")
            lines[key] = group[["lens", "pixel_m", "margin", "observable"]].to_dict(orient="records")
        ax.axhline(1.0, color=RED, lw=1.2, ls="--", label="detection threshold")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ticks = sorted(at["pixel_m"].mul(1e3).round(6).unique())
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{t:.1f}" for t in ticks], fontsize=8)
        ax.invert_xaxis()
        ax.set_xlabel(f"thermal pixel at {range_m:g} m (mm), finer to the right")
        ax.set_ylabel("change over threshold")
        ax.set_title(f"{FAMILY.get(family, family)}s", fontsize=10)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=7, loc="upper left", ncol=1)
    fig.suptitle(f"How the thermal margin grows as the pixel shrinks, every Boson VGA lens at {range_m:g} m", fontsize=11)
    fig.tight_layout()
    return fig, {"range_m": range_m, "families": list(families), "lines": lines}


def found_by_range(sweep: pd.DataFrame, lenses: pd.DataFrame, admissible_from_m: float, selected: dict) -> tuple[plt.Figure, dict]:
    """Confirmed non-control sites against the common range for each lens, the inadmissible ranges shaded and the selected pair marked."""
    scored = sweep[~sweep["control"]]
    counts = scored.groupby(["lens", "range_m"], as_index=False)["observable"].sum()
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    cmap = plt.get_cmap("viridis", len(lenses))
    ordered = list(lenses.sort_values("focal_length_m")["lens"])
    offsets = np.linspace(-0.12, 0.12, len(ordered)) if len(ordered) > 1 else np.zeros(1)
    for n, lens in enumerate(ordered):
        part = counts[counts["lens"] == lens].sort_values("range_m")
        focal = float(lenses.set_index("lens").loc[lens, "focal_length_m"])
        ax.plot(part["range_m"], part["observable"] + offsets[n], marker="o", color=cmap(n), label=f"{focal * 1e3:.1f} mm lens")
    lo = float(scored["range_m"].min())
    if admissible_from_m > lo:
        ax.axvspan(lo - 0.5, admissible_from_m, color="#cccccc", alpha=0.5, label="below a site's minimum feasible range")
    ax.plot([selected["range_m"]], [selected["confirmed"]], marker="*", ms=18, color=RED, ls="none", label=f"selected: {selected['focal_length_m'] * 1e3:.1f} mm at {selected['range_m']:g} m")
    ax.set_xlabel("common range from every site (m)")
    ax.set_ylabel(f"sites confirmed of {scored['anomaly_key'].nunique()}")
    ax.set_title("Thermal confirmations against range, one line per lens, offset slightly so equal counts stay visible", fontsize=10)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig, {"counts": counts.to_dict(orient="records"), "admissible_from_m": admissible_from_m, "selected": selected}


def _window_panel(ax, window: np.ndarray, pixel_m: float, title: str, cmap: str, vmin: float, vmax: float):
    half = window.shape[1] * pixel_m * 1e3 / 2
    halfh = window.shape[0] * pixel_m * 1e3 / 2
    image = ax.imshow(window, cmap=cmap, vmin=vmin, vmax=vmax, extent=(-half, half, -halfh, halfh), interpolation="nearest")
    ax.set_title(title, fontsize=7.5)
    ax.tick_params(labelsize=6)
    return image


def thermal_windows(windows_dir: Path, rows: list[dict], half_width_m: float) -> tuple[plt.Figure, dict]:
    """Each listed site through the wide lens and the zoom at the same range: the damaged apparent temperature and the change from healthy, cropped to one physical half-width, one shared change scale per site."""
    fig, axes = plt.subplots(len(rows), 4, figsize=(13.0, 3.0 * len(rows)), squeeze=False)
    side = []
    for r, row in enumerate(rows):
        panels = []
        for name in ("wide", "zoom"):
            data = np.load(Path(windows_dir) / row[name]["file"])
            pixel_m = float(data["pixel_m"])
            keep = max(1, int(math.ceil(half_width_m / pixel_m)))
            cy, cx = (int(round(v)) for v in data["centre_px"])
            sl = (slice(max(0, cy - keep), cy + keep + 1), slice(max(0, cx - keep), cx + keep + 1))
            damaged, healthy = data["combined"][sl], data["healthy"][sl]
            panels.append({"name": name, "damaged": damaged, "change": damaged - healthy, "pixel_m": pixel_m, **row[name]})
        temp_lo = min(float(np.nanpercentile(p["damaged"], 1)) for p in panels)
        temp_hi = max(float(np.nanpercentile(p["damaged"], 99)) for p in panels)
        scale = max(max(float(np.nanmax(np.abs(p["change"]))) for p in panels), 1e-6)
        for c, p in enumerate(panels):
            verdict = "confirmed" if p["observable"] else "not confirmed"
            lens = f"{p['focal_length_m'] * 1e3:.1f} mm lens, {p['pixel_m'] * 1e3:.1f} mm/px"
            im_t = _window_panel(axes[r][2 * c], p["damaged"], p["pixel_m"], f"{lens}\ndamaged, apparent K", "inferno", temp_lo, temp_hi)
            im_d = _window_panel(axes[r][2 * c + 1], p["change"], p["pixel_m"], f"{lens}\nchange from healthy: {verdict}, margin {p['margin']:.2g}", "coolwarm", -scale, scale)
            side.append({"anomaly_key": row["anomaly_key"], "lens": p["lens"], "pixel_m": p["pixel_m"], "margin": p["margin"], "observable": p["observable"], "change_peak_k": float(np.nanmax(np.abs(p["change"])))})
        fig.colorbar(im_t, ax=axes[r][2], fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
        fig.colorbar(im_d, ax=axes[r][3], fraction=0.046, pad=0.02).set_label("K", fontsize=7)
        axes[r][0].set_ylabel(f"{row['anomaly_key']} {FAMILY.get(row['family_class'], row['family_class'])} {_size_text(row['characteristic_size_m'])}\nposition (mm)", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("position (mm)", fontsize=7)
    fig.suptitle(f"Wide thermal lens against the zoom at {rows[0]['wide']['range_m']:g} m, {half_width_m * 1e3:.0f} mm either side of each site", fontsize=11)
    fig.tight_layout()
    return fig, {"half_width_m": half_width_m, "panels": side}
