"""Figures of the damage-detection experiment, drawn from a run's own tables, pair frames and renders so the notebook and the report show the same pictures."""

import json
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Rectangle

from dtlib import renders

STATUS_COLOUR = {"visible": "#76b900", "unresolved": "#f2c94c", "below_resolution": "#3a3a3a", "occluded": "#8a8a8a", "out_of_frame": "#eb5757"}
STATUS_RANK = {s: i for i, s in enumerate(STATUS_COLOUR)}
STATUS_TEXT = {"visible": "visible", "unresolved": "resolved, no contrast", "below_resolution": "under 2 pixels", "occluded": "hidden", "out_of_frame": "out of frame"}
FAMILY = {"micrometeoroid_crater": "crater", "film_perforation": "perforation", "membrane_or_panel_tear": "tear"}
FAMILY_COLOUR = {"micrometeoroid_crater": "#f2c94c", "film_perforation": "#76b900", "membrane_or_panel_tear": "#56ccf2"}
CONDITION_TEXT = {"A": "v2 navigation, floods off", "B": "v2 navigation, floods on", "Z": "v3 zoom, no light", "C": "v3 zoom, strobes"}
COLUMNS = [("A", "v2 nav,\nfloods off"), ("B", "v2 nav,\nfloods on"), ("Z", "v3 zoom,\nno light"), ("C", "v3 zoom,\nstrobes"), ("D", "v3 zoom,\nbracket"), ("L", "v3 LWIR")]
OUTLINE = "#eb5757"
MID_CODE = 118.0

PLACE = {"standoff": "at the standoff shell", "site": "at the site range", "survey": "on the survey ring"}

def resolvable_px() -> float:
    """The observability rule's minimum footprint in pixels, read where the rule reads it."""
    return float(os.environ.get("G1_12S_RESOLVABLE_PIXELS", "2"))


def condition_text(cond: str) -> str:
    """Plain words for a capture condition, bracket frames by index."""
    return CONDITION_TEXT.get(cond, f"v3 zoom, bracket frame {cond[1:]}" if cond.startswith("D") else cond)


def load_tables(run_dir) -> dict:
    """The tables a damage-detection run wrote, with pixel centres parsed."""
    tables = Path(run_dir) / "tables"
    out = {name: pd.read_csv(tables / f"{name}.csv") for name in ("site_matrix", "verdicts", "truth_check", "lwir_verdicts")}
    if (tables / "zoom_verdicts.csv").exists():
        out["zoom_verdicts"] = pd.read_csv(tables / "zoom_verdicts.csv")
    out["verdicts"]["projected_center_px"] = out["verdicts"]["projected_center_px"].map(lambda v: json.loads(v) if isinstance(v, str) else v)
    for frame in ("site_matrix", "truth_check"):
        out[frame]["control"] = out[frame]["control"].astype(str).str.lower() == "true"
    size = out["truth_check"].set_index("anomaly_key")["characteristic_size_m"]
    out["site_matrix"]["size_m"] = out["site_matrix"]["anomaly_key"].map(size)
    return out


def lwir_status(row) -> str:
    """The LWIR verdict in the optical rule's words: under the footprint minimum, else visible or no contrast by the chain's own threshold."""
    if not bool(row["in_frame"]):
        return "out_of_frame"
    if float(row["footprint_px"]) < resolvable_px():
        return "below_resolution"
    return "visible" if bool(row["observable"]) else "unresolved"


def display(rgb: np.ndarray, gain: float) -> np.ndarray:
    """Captured 8-bit codes times a stated display gain, clipped."""
    return np.clip(np.asarray(rgb, dtype=float) * gain, 0, 255).astype(np.uint8)


def auto_gain(crop: np.ndarray, target: float = 200.0, cap: float = 64.0) -> float:
    """The power-of-two display gain that brings the crop's bright end near the target code, never below one."""
    top = max(float(np.percentile(crop, 99.5)), 1.0)
    if top >= target:
        return 1.0
    return float(min(cap, 2 ** math.floor(math.log2(target / top))))


def pair_window(run_dir, verdict, width_m: float) -> dict:
    """Damaged and healthy crops of one physical width centred on the site, the damage mask and the per-pixel change, zero-padded at frame edges."""
    pair_id = verdict["pair"]
    root = Path(run_dir) / "pairs" / pair_id
    damaged = renders.load_view(root, f"{pair_id}__d")["arrays"]["rgb"][..., :3]
    healthy = renders.load_view(root, f"{pair_id}__h")["arrays"]["rgb"][..., :3]
    mask = np.load(root / verdict["mask"])
    px_m = float(verdict["pixel_footprint_m"])
    half = max(2, int(math.ceil(0.5 * width_m / px_m)))
    cx, cy = (int(round(c)) for c in verdict["projected_center_px"])
    pad = ((half, half), (half, half), (0, 0))
    window = (slice(cy, cy + 2 * half + 1), slice(cx, cx + 2 * half + 1))
    d = np.pad(damaged, pad)[window].astype(float)
    h = np.pad(healthy, pad)[window].astype(float)
    m = np.pad(mask, pad[:2])[window]
    half_mm = (half + 0.5) * px_m * 1e3
    return {"damaged": d, "healthy": h, "mask": m, "change": np.abs(d - h).max(axis=2), "half_px": half, "px_m": px_m, "extent": (-half_mm, half_mm, -half_mm, half_mm), "status": verdict["status"],
            "footprint_px": float(verdict["projected_footprint_px"]), "range_m": float(verdict["geometric_range_m"]), "condition": verdict["condition"], "pair": pair_id}


def best_condition(run_dir, verdicts: pd.DataFrame, key: str, distance: str, preset: str, vehicle: str, width_m: float) -> pd.Series:
    """The vehicle's frame to show: the best verdict, then the most contrast pixels, then the crop whose median code sits nearest mid-scale so it is neither black nor saturated."""
    rows = verdicts[(verdicts["anomaly_key"] == key) & (verdicts["distance"] == distance) & (verdicts["preset"] == preset) & (verdicts["vehicle"] == vehicle)].copy()
    rows["rank"] = rows["status"].map(STATUS_RANK)
    rows["exposure_gap"] = [abs(float(np.median(pair_window(run_dir, r, width_m)["damaged"])) - MID_CODE) for _, r in rows.iterrows()]
    return rows.sort_values(["rank", "contrast_pixels", "exposure_gap"], ascending=[True, False, True]).iloc[0]


def _size_text(size_m: float) -> str:
    """A site size in millimetres, or micrometres below a hundredth of a millimetre."""
    return f"{size_m * 1e6:.1f} um" if size_m < 1e-5 else f"{size_m * 1e3:.2f} mm"


def _site_label(row) -> str:
    return f"{row.anomaly_key}  {FAMILY[row.family_class]} {_size_text(row.size_m)}{'  (control)' if row.control else ''}"


def thermal_status(row) -> str:
    """The thermal verdict by the fault pack's LWIR rule alone: visible when its change reaches the rule's threshold, else no contrast, with no optical footprint minimum."""
    if not bool(row["in_frame"]):
        return "out_of_frame"
    return "visible" if bool(row["observable"]) else "unresolved"


def detection_matrix(tables: dict, radii_m: dict, bracket: list, *, columns: list | None = None, thermal: dict | None = None, titles: dict | None = None, footprint_gate: bool = True) -> tuple:
    """Every site against each camera and lighting state at each distance, coloured by verdict, with a found-of row; thermal columns read their own verdict tables, gated by the optical footprint minimum unless the pack's LWIR rule alone is asked for."""
    columns = columns or COLUMNS
    thermal = thermal or {"L": "lwir_verdicts"}
    sm = tables["site_matrix"]
    rows = sm[sm["preset_role"] == "family"].copy()
    rows["family_order"] = rows["family_class"].map({f: i for i, f in enumerate(FAMILY)})
    status_of = tables["verdicts"].set_index(["anomaly_key", "distance", "preset", "condition"])["status"]
    thermal_of = {cond: tables[name].set_index(["anomaly_key", "distance"]) for cond, name in thermal.items()}
    n_sites = rows["anomaly_key"].nunique()
    fig, axes = plt.subplots(1, len(radii_m), figsize=(6.4 / 6 * len(columns) * len(radii_m) + 1.6, 0.36 * n_sites + 2.6), squeeze=False)
    cells = []
    for ax, (dist, radius) in zip(axes[0], radii_m.items(), strict=True):
        part = rows[rows["distance"] == dist].sort_values(["family_order", "size_m", "anomaly_key"]).reset_index(drop=True)
        for i, r in enumerate(part.itertuples()):
            for j, (cond, _) in enumerate(columns):
                if cond == "D":
                    status = min((status_of[(r.anomaly_key, dist, r.preset, c)] for c in bracket), key=STATUS_RANK.get)
                elif cond in thermal_of:
                    row = thermal_of[cond].loc[(r.anomaly_key, dist)]
                    status = lwir_status(row) if footprint_gate else thermal_status(row)
                else:
                    status = status_of[(r.anomaly_key, dist, r.preset, cond)]
                ax.add_patch(Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, color=STATUS_COLOUR[status]))
                cells.append({"distance": dist, "anomaly_key": r.anomaly_key, "column": cond, "status": status})
            if i and part.loc[i, "family_class"] != part.loc[i - 1, "family_class"]:
                ax.axhline(i, color="#121212", lw=1.2)
            if ax is axes[0][0]:
                ax.text(-0.15, i + 0.5, _site_label(r), ha="right", va="center", fontsize=8)
        found = part[~part["control"]]
        for j, (cond, _) in enumerate(columns):
            hits = sum(1 for c in cells if c["distance"] == dist and c["column"] == cond and c["status"] == "visible" and c["anomaly_key"] in set(found["anomaly_key"]))
            ax.text(j + 0.5, len(part) + 0.6, f"{hits} of {len(found)}", ha="center", va="center", fontsize=9, fontweight="bold")
        ax.set(xlim=(0, len(columns)), ylim=(len(part) + 1.1, 0), yticks=[])
        ax.set_xticks(np.arange(len(columns)) + 0.5)
        ax.set_xticklabels([c[1] for c in columns], fontsize=8)
        ax.xaxis.tick_top()
        ax.set_title((titles or {}).get(dist, f"{dist}: inspector on the {radius:.1f} m sphere"), fontsize=10, pad=34)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in STATUS_COLOUR.values()]
    fig.legend(handles, [STATUS_TEXT[s] for s in STATUS_COLOUR], loc="lower center", ncol=len(STATUS_COLOUR), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig, {"cells": cells, "sites": int(n_sites), "rule": "the fault pack's observability rule per pair; bracket is visible when any bracket frame is; LWIR by the chain's threshold with the optical footprint minimum", "resolvable_px": resolvable_px()}


def _crop_panel(ax, crop, title: str, gain: float, size_m: float) -> None:
    ax.imshow(display(crop["damaged"], gain), interpolation="nearest", extent=crop["extent"])
    if crop["mask"].any():
        ax.contour(crop["mask"].astype(float), levels=[0.5], colors=OUTLINE, linewidths=1.0, extent=crop["extent"], origin="upper")
    ax.add_patch(Circle((0.0, 0.0), 0.5 * size_m * 1e3, fill=False, ec=OUTLINE, lw=1.0, ls="--"))
    ax.set(xlim=crop["extent"][:2], ylim=crop["extent"][2:])
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("mm", fontsize=7)
    ax.tick_params(labelsize=6)


def site_crops(run_dir, tables: dict, keys: list, width_m: float, size_margin: float, distance: str = "standoff") -> tuple:
    """One row per site: v2's best frame and v3's best frame at equal physical width, at least size_margin times the site's true size, then where each changed from healthy to damaged on one shared scale."""
    verdicts, sm = tables["verdicts"], tables["site_matrix"]
    fig = plt.figure(figsize=(16, 4.3 * len(keys)), layout="constrained")
    rows_fig = np.atleast_1d(fig.subfigures(len(keys), 1))
    records = []
    for sub, key in zip(rows_fig, keys, strict=True):
        site = sm[(sm["anomaly_key"] == key) & (sm["distance"] == distance) & (sm["preset_role"] == "family")].iloc[0]
        site_width = max(width_m, size_margin * float(site["size_m"]))
        crops = {}
        for vehicle in ("v2", "v3"):
            pick = best_condition(run_dir, verdicts, key, distance, site["preset"], vehicle, site_width)
            crops[vehicle] = pair_window(run_dir, pick, site_width)
        vmax = max(8.0, *(float(c["change"].max()) for c in crops.values()))
        axes = sub.subplots(1, 4)
        for j, (vehicle, crop) in enumerate(crops.items()):
            gain = auto_gain(crop["damaged"])
            title = f"{condition_text(crop['condition'])}: {STATUS_TEXT[crop['status']]}\n{crop['footprint_px']:.1f} px across, {crop['px_m'] * 1e3:.2f} mm per pixel at {crop['range_m']:.1f} m, display gain x{gain:g}"
            _crop_panel(axes[j], crop, title, gain, float(site["size_m"]))
            image = axes[2 + j].imshow(crop["change"], cmap="magma", vmin=0, vmax=vmax, interpolation="nearest", extent=crop["extent"])
            axes[2 + j].add_patch(Circle((0.0, 0.0), 0.5 * float(site["size_m"]) * 1e3, fill=False, ec="#e8e8e8", lw=0.8, ls="--"))
            axes[2 + j].set(xlim=crop["extent"][:2], ylim=crop["extent"][2:])
            axes[2 + j].set_title(f"{vehicle}: damaged against healthy, peak {crop['change'].max():.0f} codes", fontsize=8)
            axes[2 + j].set_xlabel("mm", fontsize=7)
            axes[2 + j].tick_params(labelsize=6)
            records.append({"anomaly_key": key, "vehicle": vehicle, "crop_width_m": site_width, "condition": crop["condition"], "pair": crop["pair"], "status": crop["status"], "footprint_px": crop["footprint_px"], "pixel_mm": crop["px_m"] * 1e3, "range_m": crop["range_m"], "display_gain": gain, "change_peak": float(crop["change"].max()), "change_scale_max": vmax})
        sub.colorbar(image, ax=axes[2:], shrink=0.8, label="change, 8-bit codes")
        sub.suptitle(f"{key}: {FAMILY[site['family_class']]} {float(site['size_m']) * 1e3:.2f} mm across {PLACE.get(distance, f'at the {distance} shell')}; dashed circle is the true size, solid outline the labelled pixels", fontsize=10, fontweight="bold")
    return fig, {"crops": records, "crop_width_m": width_m, "size_margin": size_margin, "distance": distance}


def _project(points: np.ndarray, sidecar: dict) -> np.ndarray:
    """Pixel coordinates of world points in a capture's camera."""
    m, k = np.asarray(sidecar["camera_to_world"]), sidecar["camera_intrinsics"]
    local = (np.atleast_2d(points) - m[3, :3]) @ m[:3, :3].T
    return np.stack([k["cx"] + k["fx"] * local[:, 0] / -local[:, 2], k["cy"] - k["fy"] * local[:, 1] / -local[:, 2]], axis=1)


def field_scale(run_dir, tables: dict, key: str, inset_width_m: float, lens_mm: dict, distance: str = "standoff") -> tuple:
    """The v2 frame with the whole v3 telephoto field drawn on it, beside the v3 frame with the site circled and magnified."""
    sm, verdicts = tables["site_matrix"], tables["verdicts"]
    site = sm[(sm["anomaly_key"] == key) & (sm["distance"] == distance) & (sm["preset_role"] == "family")].iloc[0]
    v2 = verdicts[(verdicts["pair"] == f"{key}__{distance}__{site['preset']}__A")].iloc[0]
    v3 = best_condition(run_dir, verdicts, key, distance, site["preset"], "v3", inset_width_m)
    frames = {}
    for name, row in (("v2", v2), ("v3", v3)):
        view = renders.load_view(Path(run_dir) / "pairs" / row["pair"], f"{row['pair']}__d")
        frames[name] = (view["arrays"]["rgb"][..., :3], view["sidecar"])
    k_t = frames["v3"][1]["camera_intrinsics"]
    m_t = np.asarray(frames["v3"][1]["camera_to_world"])
    rng = float(v3["geometric_range_m"])
    corners = np.array([[0, 0], [k_t["width"], 0], [k_t["width"], k_t["height"]], [0, k_t["height"]], [0, 0]], dtype=float)
    rays = np.stack([(corners[:, 0] - k_t["cx"]) / k_t["fx"], -(corners[:, 1] - k_t["cy"]) / k_t["fy"], -np.ones(len(corners))], axis=1)
    rays = rays / -rays[:, 2:3]
    world = m_t[3, :3] + (rays * rng) @ m_t[:3, :3]
    box = _project(world, frames["v2"][1])
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.4), layout="constrained")
    gains = {}
    for ax, (name, row) in zip(axes, (("v2", v2), ("v3", v3)), strict=True):
        rgb = frames[name][0]
        gains[name] = auto_gain(rgb)
        ax.imshow(display(rgb, gains[name]))
        cx, cy = row["projected_center_px"]
        ax.add_patch(Circle((cx, cy), 0.035 * rgb.shape[0], fill=False, ec=OUTLINE, lw=1.6))
        ax.set(xticks=[], yticks=[])
    axes[0].plot(box[:, 0], box[:, 1], color="#76b900", lw=1.8)
    axes[0].set_title(f"v2 navigation camera, {lens_mm['v2']:.0f} mm lens, floods off, {float(v2['pixel_footprint_m']) * 1e3:.2f} mm per pixel at {float(v2['geometric_range_m']):.1f} m\ngreen box: the whole v3 zoom field; red circle: {key}; display gain x{gains['v2']:g}", fontsize=10)
    axes[1].set_title(f"{condition_text(v3['condition'])}, {lens_mm['v3']:.0f} mm lens, {float(v3['pixel_footprint_m']) * 1e3:.2f} mm per pixel at {rng:.1f} m\nred circle: {key}, {STATUS_TEXT[v3['status']]}; display gain x{gains['v3']:g}", fontsize=10)
    crop = pair_window(run_dir, v3, inset_width_m)
    inset = axes[1].inset_axes([0.62, 0.02, 0.36, 0.36])
    inset.imshow(display(crop["damaged"], auto_gain(crop["damaged"])), interpolation="nearest", extent=crop["extent"])
    inset.add_patch(Circle((0.0, 0.0), 0.5 * float(site["size_m"]) * 1e3, fill=False, ec=OUTLINE, lw=1.0, ls="--"))
    inset.set_title(f"{inset_width_m * 1e3:.0f} mm around the site", fontsize=8, color="#e8e8e8", pad=2)
    inset.tick_params(labelsize=6, colors="#e8e8e8")
    fraction = float((box[:4, 0].max() - box[:4, 0].min()) * (box[:4, 1].max() - box[:4, 1].min()) / (frames["v2"][0].shape[0] * frames["v2"][0].shape[1]))
    return fig, {"site": key, "range_m": rng, "telephoto_box_px": box.round(2).tolist(), "box_area_fraction": fraction, "display_gain": gains, "pixel_mm": {"v2": float(v2["pixel_footprint_m"]) * 1e3, "v3": float(v3["pixel_footprint_m"]) * 1e3}, "v3_condition": v3["condition"]}


def shadow_crater(run_dir, tables: dict, key: str, preset: str, width_m: float, distance: str = "standoff") -> tuple:
    """One shadowed site four ways at one display gain, with the code profile through the site so dark stays dark and a lit crater reads as a peak."""
    verdicts = tables["verdicts"]
    size_m = float(tables["truth_check"].set_index("anomaly_key").loc[key, "characteristic_size_m"])
    panels = ["Z", "C", "B", "A"]
    crops = {c: pair_window(run_dir, verdicts[verdicts["pair"] == f"{key}__{distance}__{preset}__{c}"].iloc[0], width_m) for c in panels}
    gain = auto_gain(np.concatenate([c["damaged"].ravel() for c in crops.values()]))
    fig = plt.figure(figsize=(17, 8.2), layout="constrained")
    grid = fig.add_gridspec(2, len(panels), height_ratios=[1.0, 0.62])
    rows = []
    profile_ax = fig.add_subplot(grid[1, :])
    colours = {"Z": "#8a8a8a", "C": "#76b900", "B": "#f2994a", "A": "#3a3a3a"}
    for j, cond in enumerate(panels):
        crop = crops[cond]
        ax = fig.add_subplot(grid[0, j])
        centre = crop["half_px"]
        peak = float(crop["damaged"][max(0, centre - 1):centre + 2, max(0, centre - 1):centre + 2].max())
        title = f"{condition_text(cond)}: {STATUS_TEXT[crop['status']]}\npeak at the site {peak:.0f} of 255, {crop['px_m'] * 1e3:.2f} mm per pixel"
        _crop_panel(ax, crop, title, gain, size_m)
        line = crop["damaged"][centre].mean(axis=1)
        x_mm = (np.arange(len(line)) - centre) * crop["px_m"] * 1e3
        profile_ax.step(x_mm, line, where="mid", color=colours[cond], lw=1.6, label=f"{condition_text(cond)} ({STATUS_TEXT[crop['status']]})")
        rows.append({"condition": cond, "status": crop["status"], "peak_code": peak, "mean_code": float(crop["damaged"].mean()), "pixel_mm": crop["px_m"] * 1e3})
    profile_ax.axvspan(-0.5 * size_m * 1e3, 0.5 * size_m * 1e3, color=OUTLINE, alpha=0.15, label=f"true extent, {size_m * 1e3:.2f} mm")
    profile_ax.set(xlabel="mm along the row through the site", ylabel="captured code, 0 to 255", xlim=(-0.5 * width_m * 1e3, 0.5 * width_m * 1e3), ylim=(0, max(10.0, max(r["peak_code"] for r in rows) * 1.1)))
    profile_ax.legend(fontsize=8, loc="upper right")
    profile_ax.grid(alpha=0.3)
    fig.suptitle(f"{key}, a {size_m * 1e3:.2f} mm mirror crater in the sunshield's shadow {PLACE.get(distance, f'at the {distance} shell')}; every image at display gain x{gain:g}", fontsize=11, fontweight="bold")
    return fig, {"site": key, "preset": preset, "display_gain": gain, "panels": rows, "crop_width_m": width_m}


def vehicle_sheet(sheet_dir, callouts: list, detail_margin: float = 0.45) -> tuple:
    """v2 and v3 from one camera, whole and around the payload deck, the new parts numbered at their recorded mounts with a legend."""
    views = {name: renders.load_view(Path(sheet_dir), f"sheet_{name}") for name in ("v2", "v3")}
    rgb = {name: v["arrays"]["rgb"][..., :3] for name, v in views.items()}
    sidecar = views["v3"]["sidecar"]
    height, width = rgb["v3"].shape[:2]
    occupied = np.zeros((height, width), dtype=bool)
    for v in views.values():
        depth = np.asarray(v["arrays"]["distance_to_camera"], dtype=float)
        occupied |= np.isfinite(depth) & (depth > 0) & (depth < 1e6)
    ys, xs = np.nonzero(occupied)
    margin = int(0.03 * height)
    whole = (slice(max(0, ys.min() - margin), min(height, ys.max() + margin)), slice(max(0, xs.min() - margin), min(width, xs.max() + margin)))
    marks = [(c, _project(np.asarray(c["points"]), sidecar)) for c in callouts]
    every = np.concatenate([p for _, p in marks])
    lo, hi = every.min(axis=0), every.max(axis=0)
    side = max(float((hi - lo).max()) * (1 + 2 * detail_margin), 0.3 * height)
    centre = 0.5 * (lo + hi)
    x0, y0 = int(max(0, centre[0] - side / 2)), int(max(0, centre[1] - side / 2))
    detail = (slice(y0, min(height, int(y0 + side))), slice(x0, min(width, int(x0 + side))))
    fig = plt.figure(figsize=(17, 11.5), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.72], height_ratios=[1, 1])
    for j, name in enumerate(("v2", "v3")):
        ax = fig.add_subplot(grid[0, j])
        ax.imshow(rgb[name][whole])
        ax.add_patch(Rectangle((detail[1].start - whole[1].start, detail[0].start - whole[0].start), detail[1].stop - detail[1].start, detail[0].stop - detail[0].start, fill=False, ec="#76b900", lw=1.4))
        ax.set(xticks=[], yticks=[])
        ax.set_title(f"VERITAS H {name}", fontsize=12, fontweight="bold")
        ax = fig.add_subplot(grid[1, j])
        ax.imshow(rgb[name][detail])
        ax.set(xticks=[], yticks=[])
        ax.set_title(f"{name}, payload deck (green box above)", fontsize=10)
        if name == "v3":
            for callout, pixels in marks:
                for px in pixels:
                    ax.annotate(str(callout["number"]), xy=(px[0] - detail[1].start, px[1] - detail[0].start), xytext=(0, 0), textcoords="offset points", ha="center", va="center", fontsize=9, fontweight="bold", color="#121212",
                                bbox={"boxstyle": "circle,pad=0.25", "fc": "#76b900" if callout.get("new", True) else "#e8e8e8", "ec": "#121212", "lw": 0.8})
    legend = fig.add_subplot(grid[:, 2])
    legend.axis("off")
    for i, c in enumerate(callouts):
        y = 0.95 - i * 0.14
        legend.text(0.02, y, str(c["number"]), fontsize=12, fontweight="bold", va="top", bbox={"boxstyle": "circle,pad=0.3", "fc": "#76b900" if c.get("new", True) else "#e8e8e8", "ec": "#121212"})
        legend.text(0.14, y, c["label"], fontsize=11, fontweight="bold", va="top")
        legend.text(0.14, y - 0.035, c["text"], fontsize=9.5, va="top", wrap=True)
    legend.text(0.02, 0.95 - len(callouts) * 0.14, "Green: added in v3. Grey: kept from v2.\nPresentation lighting: the mission Sun over the camera's\nshoulder plus a dome fill, used on this sheet only.", fontsize=8.5, va="top", color="#3a3a3a")
    sidecar_out = {"callouts": [{"number": c["number"], "label": c["label"], "text": c["text"], "points_body_m": np.asarray(c["points"]).round(4).tolist(), "pixels": p.round(1).tolist()} for c, p in marks],
                   "whole_window_px": [whole[0].start, whole[0].stop, whole[1].start, whole[1].stop], "detail_window_px": [detail[0].start, detail[0].stop, detail[1].start, detail[1].stop]}
    return fig, sidecar_out


def pose_layout(los: pd.DataFrame, outline: np.ndarray, centre, shells: dict, near: str = "standoff", near_label: str = "standoff pose") -> tuple:
    """Every pose seen from above and from the side, joined to its site, with JWST's outline and the shells."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2), layout="constrained")
    ring = np.linspace(0, 2 * np.pi, 360)
    for ax, (a, b, name) in zip(axes, ((0, 1, "from above (x, y)"), (0, 2, "from the side (x, z)")), strict=True):
        ax.scatter(outline[:, a], outline[:, b], s=0.15, c="#8a8a8a", alpha=0.35, rasterized=True)
        for label, (radius, colour) in shells.items():
            ax.plot(centre[a] + radius * np.cos(ring), centre[b] + radius * np.sin(ring), color=colour, lw=0.9, ls="--", label=f"{label}, {radius:.1f} m")
        for row in los.itertuples():
            site, eye = np.asarray(row.look_at), np.asarray(row.position)
            ax.plot([site[a], eye[a]], [site[b], eye[b]], color=FAMILY_COLOUR[row.family_class], lw=0.7, alpha=0.8, ls="-" if row.distance == near else ":")
            ax.scatter(eye[a], eye[b], color=FAMILY_COLOUR[row.family_class], s=18, marker="o" if row.distance == near else "^", edgecolors="#121212", linewidths=0.3)
        ax.set_aspect("equal")
        ax.set(xlabel="xyz"[a] + " m", ylabel="xyz"[b] + " m", title=f"JWST {name}")
        ax.grid(alpha=0.25)
    handles = [plt.Line2D([], [], color=c, marker="o", ls="", label=FAMILY[f]) for f, c in FAMILY_COLOUR.items()]
    handles += [plt.Line2D([], [], color="#3a3a3a", marker="o", ls="-", label=near_label), plt.Line2D([], [], color="#3a3a3a", marker="^", ls=":", label="survey-ring pose")]
    handles += [plt.Line2D([], [], color=colour, ls="--", label=f"{label}, {radius:.1f} m") for label, (radius, colour) in shells.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False)
    fig.get_layout_engine().set(rect=(0, 0.06, 1, 0.94))
    return fig, {"poses": int(len(los)), "shells_m": {k: v[0] for k, v in shells.items()}}
