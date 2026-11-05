"""Visual evidence for the render stages: view grids with colourised labels, exposure histograms, ladder curves and the LOD curve."""

from __future__ import annotations

import hashlib
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from dtlib.figures import ACCENT, BODY_TEXT, GRID, PANEL, SERIES_COLORS, use_project_theme
from programs.imagestats import BACKGROUND_LABEL, UNLABELLED_LABEL, boundary_edges, encode_normals_png, flatten_alpha, luminance, subject_mask

BACKGROUND_RGB = (0, 0, 0)
UNLABELLED_RGB = (255, 0, 255)
KIND_TITLES = {"rgb": "rgb", "depth": "depth (log, subject)", "normals": "normals (world)", "semantic": "semantic", "instance": "instance", "wireframe": "wireframe (id edges)", "material": "material id"}


def _class_of(entry: Any, semantic_type: str) -> str:
    """The class name an idToLabels value carries, or the raw text for a prim path."""
    if isinstance(entry, dict):
        value = entry.get(semantic_type)
        if value is None and entry:
            value = next(iter(entry.values()))
        return str(value)
    return str(entry)


def semantic_palette(id_to_labels: dict[Any, Any], semantic_type: str = "class") -> dict[int, tuple[int, int, int]]:
    """Deterministic colour per id: classes coloured by sorted name, BACKGROUND black, UNLABELLED magenta."""
    classes = sorted({_class_of(v, semantic_type) for v in id_to_labels.values()} - {BACKGROUND_LABEL, UNLABELLED_LABEL})
    # tab20 keeps neighbouring classes distinguishable up to twenty; beyond that the hue wheel is spread evenly.
    if len(classes) <= 20:
        cmap = plt.get_cmap("tab20")
        by_class = {name: tuple(int(round(c * 255)) for c in cmap(i)[:3]) for i, name in enumerate(classes)}
    else:
        cmap = plt.get_cmap("hsv")
        by_class = {name: tuple(int(round(c * 255)) for c in cmap(i / len(classes))[:3]) for i, name in enumerate(classes)}
    palette: dict[int, tuple[int, int, int]] = {}
    for ident, entry in id_to_labels.items():
        name = _class_of(entry, semantic_type)
        if name == BACKGROUND_LABEL:
            palette[int(ident)] = BACKGROUND_RGB
        elif name == UNLABELLED_LABEL:
            palette[int(ident)] = UNLABELLED_RGB
        else:
            palette[int(ident)] = by_class[name]
    return palette


def instance_palette(ids: np.ndarray) -> dict[int, tuple[int, int, int]]:
    """Colour per instance id from a hash of the id, so the same instance looks the same across views."""
    palette: dict[int, tuple[int, int, int]] = {}
    for ident in np.unique(np.asarray(ids)).tolist():
        ident = int(ident)
        if ident == 0:
            palette[ident] = BACKGROUND_RGB
            continue
        digest = hashlib.sha256(str(ident).encode("utf-8")).digest()
        palette[ident] = (64 + digest[0] % 192, 64 + digest[1] % 192, 64 + digest[2] % 192)
    return palette


def material_palette(names: list[str]) -> dict[int, tuple[int, int, int]]:
    """Deterministic colour per material index from a dtlib.materialmap name table: index 0 (background) black, the rest by sorted name."""
    if not names:
        raise ValueError("material_palette needs a name table with the background at index 0")
    coloured = sorted(set(names[1:]))
    if len(coloured) <= 20:
        cmap = plt.get_cmap("tab20")
        by_name = {name: tuple(int(round(c * 255)) for c in cmap(i)[:3]) for i, name in enumerate(coloured)}
    else:
        cmap = plt.get_cmap("hsv")
        by_name = {name: tuple(int(round(c * 255)) for c in cmap(i / len(coloured))[:3]) for i, name in enumerate(coloured)}
    palette: dict[int, tuple[int, int, int]] = {0: BACKGROUND_RGB}
    for index, name in enumerate(names[1:], start=1):
        palette[index] = by_name[name]
    return palette


def colourise_ids(ids: np.ndarray, palette: dict[int, tuple[int, int, int]], missing: tuple[int, int, int] = UNLABELLED_RGB) -> np.ndarray:
    """Map an id buffer to rgb uint8 through a palette; ids outside the palette get the missing colour."""
    id_array = np.asarray(ids)
    if id_array.ndim == 3:
        id_array = id_array[..., 0]
    out = np.empty((*id_array.shape, 3), dtype=np.uint8)
    out[...] = missing
    for ident, colour in palette.items():
        out[id_array == ident] = colour
    return out


def _depth_panel(depth: np.ndarray, background_cut_m: float | None) -> np.ndarray:
    """Log-normalised depth on the subject; background and invalid pixels drawn black."""
    depth_array = np.asarray(depth, dtype=np.float64)
    if depth_array.ndim == 3:
        depth_array = depth_array[..., 0]
    cut = float(background_cut_m) if background_cut_m is not None else float("inf")
    mask = subject_mask(depth_array, cut)
    panel = np.zeros(depth_array.shape, dtype=np.float64)
    if mask.any():
        values = np.log(depth_array[mask])
        low, high = float(values.min()), float(values.max())
        panel[mask] = 1.0 - (values - low) / (high - low) if high > low else 1.0
    return panel


def grid_figure(
    views: list[dict[str, Any]],
    kinds: tuple[str, ...] = ("rgb", "depth", "semantic", "instance"),
    max_views: int = 12,
    title: str = "",
    semantic_type: str = "class",
) -> plt.Figure:
    """A row per view (from dtlib.renders.load_view) and a column per kind, with a class legend from idToLabels."""
    use_project_theme()
    shown = views[:max_views]
    if not shown:
        raise ValueError("grid_figure needs at least one view")
    rows, cols = len(shown), len(kinds)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 2.4 * rows), squeeze=False)
    legend_entries: dict[str, tuple[int, int, int]] = {}
    for r, view in enumerate(shown):
        arrays = view["arrays"]
        labels = view.get("labels") or {}
        sidecar = view.get("sidecar", {})
        cut = (sidecar.get("rgb_stats") or {}).get("background_cut_m")
        for c, kind in enumerate(kinds):
            ax = axes[r][c]
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if kind == "rgb" and "rgb" in arrays:
                ax.imshow(flatten_alpha(arrays["rgb"]))
            elif kind == "depth" and "distance_to_camera" in arrays:
                ax.imshow(_depth_panel(arrays["distance_to_camera"], cut), cmap="magma", vmin=0.0, vmax=1.0)
            elif kind == "normals" and "normals" in arrays:
                ax.imshow(encode_normals_png(arrays["normals"])[0])
            elif kind == "wireframe" and ("instance_id_segmentation" in arrays or "instance_segmentation" in arrays):
                ids = arrays.get("instance_id_segmentation", arrays.get("instance_segmentation"))
                ax.imshow(boundary_edges(ids), cmap="gray", vmin=0.0, vmax=1.0)
            elif kind == "material" and view.get("material"):
                material = view["material"]
                palette = material_palette(material["names"])
                ax.imshow(colourise_ids(material["index"], palette))
                for index, name in enumerate(material["names"][1:], start=1):
                    if material["pixels_per_material"].get(name):
                        legend_entries.setdefault(name, palette[index])
            elif kind == "semantic" and "semantic_segmentation" in arrays:
                id_to_labels = ((labels.get("annotators") or {}).get("semantic_segmentation") or {}).get("idToLabels", {})
                palette = semantic_palette(id_to_labels, semantic_type)
                ax.imshow(colourise_ids(arrays["semantic_segmentation"], palette))
                for ident, entry in id_to_labels.items():
                    legend_entries.setdefault(_class_of(entry, semantic_type), palette[int(ident)])
            elif kind == "instance" and "instance_segmentation" in arrays:
                ax.imshow(colourise_ids(arrays["instance_segmentation"], instance_palette(arrays["instance_segmentation"])))
            elif kind == "instance" and "instance_id_segmentation" in arrays:
                ax.imshow(colourise_ids(arrays["instance_id_segmentation"], instance_palette(arrays["instance_id_segmentation"])))
            else:
                ax.text(0.5, 0.5, f"{kind}\nabsent", ha="center", va="center", color=BODY_TEXT, transform=ax.transAxes)
                ax.set_facecolor(PANEL)
            if r == 0:
                ax.set_title(KIND_TITLES.get(kind, kind), fontsize=10)
            if c == 0:
                ax.set_ylabel(view["name"], fontsize=9)
    if legend_entries:
        handles = [Patch(facecolor=np.array(colour) / 255.0, edgecolor=GRID, label=name) for name, colour in sorted(legend_entries.items())]
        fig.legend(handles=handles, loc="lower center", ncol=min(6, len(handles)), fontsize=8, frameon=True)
        fig.subplots_adjust(bottom=0.06 + 0.02 * ((len(handles) - 1) // 6))
    if title:
        fig.suptitle(title, fontsize=12)
    return fig


def filmstrip_figure(stages: list[dict[str, Any]], title: str = "") -> plt.Figure:
    """A row per rebuild stage and a column per rig view, rgb only, so the reconstruction reads top to bottom."""
    use_project_theme()
    if not stages:
        raise ValueError("filmstrip_figure needs at least one stage")
    view_names = [v["name"] for v in stages[0]["views"]]
    for entry in stages:
        if [v["name"] for v in entry["views"]] != view_names:
            raise ValueError(f"stage {entry['name']} views differ from {view_names}; the filmstrip needs identical rigs")
    rows, cols = len(stages), len(view_names)
    fig, axes = plt.subplots(rows, cols, figsize=(2.8 * cols, 1.7 * rows), squeeze=False)
    for r, entry in enumerate(stages):
        for c, view in enumerate(entry["views"]):
            ax = axes[r][c]
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if "rgb" in view["arrays"]:
                ax.imshow(flatten_alpha(view["arrays"]["rgb"]))
            else:
                ax.text(0.5, 0.5, "rgb absent", ha="center", va="center", color=BODY_TEXT, transform=ax.transAxes)
                ax.set_facecolor(PANEL)
            if r == 0:
                ax.set_title(view["name"], fontsize=8)
            if c == 0:
                ax.set_ylabel(entry["name"], fontsize=8, rotation=0, ha="right", va="center")
    if title:
        fig.suptitle(title, fontsize=12)
    fig.subplots_adjust(left=0.14)
    return fig


def delta_figure(stages: list[dict[str, Any]], title: str = "") -> tuple[plt.Figure, pd.DataFrame]:
    """Luma difference heatmaps between consecutive stages, one row per transition and a column per view, plus the per-panel means."""
    use_project_theme()
    if len(stages) < 2:
        raise ValueError("delta_figure needs at least two stages to difference")
    view_names = [v["name"] for v in stages[0]["views"]]
    rows, cols = len(stages) - 1, len(view_names)
    fig, axes = plt.subplots(rows, cols, figsize=(2.8 * cols, 1.7 * rows), squeeze=False)
    records = []
    for r in range(rows):
        before, after = stages[r], stages[r + 1]
        for c, view_name in enumerate(view_names):
            ax = axes[r][c]
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            luma_before = luminance(before["views"][c]["arrays"]["rgb"])
            luma_after = luminance(after["views"][c]["arrays"]["rgb"])
            if luma_before.shape != luma_after.shape:
                raise ValueError(f"view {view_name} resolution changed between {before['name']} and {after['name']}: {luma_before.shape} vs {luma_after.shape}")
            delta = np.abs(luma_after - luma_before)
            ax.imshow(delta, cmap="magma", vmin=0.0, vmax=1.0)
            mean_delta = float(delta.mean())
            records.append({"transition": f"{before['name']} -> {after['name']}", "view": view_name, "mean_abs_luma_delta": mean_delta, "max_abs_luma_delta": float(delta.max()), "changed_fraction_gt_1pct": float((delta > 0.01).mean())})
            ax.text(0.02, 0.04, f"{mean_delta:.4f}", transform=ax.transAxes, fontsize=7, color=ACCENT)
            if r == 0:
                ax.set_title(view_name, fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{before['name']}\n-> {after['name']}", fontsize=7, rotation=0, ha="right", va="center")
    if title:
        fig.suptitle(title, fontsize=12)
    fig.subplots_adjust(left=0.16)
    return fig, pd.DataFrame(records)


def exposure_histogram_figure(samples: dict[str, np.ndarray], band: tuple[float, float], medians: dict[str, float] | None = None, bins: int = 96) -> plt.Figure:
    """Subject-luminance histograms per name with the acceptable median band shaded and the medians marked."""
    use_project_theme()
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.axvspan(band[0], band[1], color=ACCENT, alpha=0.12, label=f"band [{band[0]:.2f}, {band[1]:.2f}]")
    for index, (name, values) in enumerate(samples.items()):
        data = np.asarray(values, dtype=np.float64).ravel()
        colour = SERIES_COLORS[index % len(SERIES_COLORS)]
        median = medians.get(name) if medians and name in medians else (float(np.median(data)) if data.size else float("nan"))
        ax.hist(data, bins=bins, range=(0.0, 1.0), histtype="step", linewidth=1.4, color=colour, label=f"{name} (median {median:.3f}, n={data.size:,})")
        if np.isfinite(median):
            ax.axvline(median, color=colour, linestyle="--", linewidth=1.0)
    ax.set_xlabel("subject luminance (Rec. 709, 8-bit scaled to [0, 1])")
    ax.set_ylabel("pixels")
    ax.set_yscale("log")
    ax.set_title("Subject luminance distribution against the exposure band")
    ax.legend(fontsize=8)
    return fig


def ladder_figure(points: list[dict[str, Any]], band: tuple[float, float], chosen: dict[str, Any] | None, title: str = "Exposure ladder") -> plt.Figure:
    """Subject median, clipped fraction and subject fraction against exposure time, with the band and the chosen point."""
    use_project_theme()
    if not points:
        raise ValueError("ladder_figure needs ladder points")
    times = np.array([float(p["exposure_time_s"]) for p in points])
    medians = np.array([float(p["median"]) for p in points])
    clipped = np.array([float(p["clipped_fraction"]) for p in points])
    subject = np.array([float(p["subject_fraction"]) for p in points])
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.axhspan(band[0], band[1], color=ACCENT, alpha=0.12, label=f"band [{band[0]:.2f}, {band[1]:.2f}]")
    ax.plot(times, medians, marker="o", color=SERIES_COLORS[0], label="subject median")
    ax.plot(times, clipped, marker="s", color=SERIES_COLORS[2], label="clipped fraction")
    ax.plot(times, subject, marker="^", color=SERIES_COLORS[1], label="subject fraction")
    if chosen is not None:
        ax.axvline(float(chosen["exposure_time_s"]), color=BODY_TEXT, linestyle=":", linewidth=1.2, label=f"chosen {float(chosen['exposure_time_s']):.3g} s (median {float(chosen['median']):.3f})")
    ax.set_xscale("log")
    ax.set_xlabel("exposure time (s)")
    ax.set_ylabel("fraction")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title)
    ax.legend(fontsize=8)
    return fig


def lod_curve_figure(curve: pd.DataFrame, threshold: float, detect_ratio: float, title: str = "Level-of-detail fidelity curve") -> plt.Figure:
    """Image delta against faces per level and rung, with the threshold and each rung's detection floor."""
    use_project_theme()
    if curve.empty:
        raise ValueError("lod_curve_figure needs a non-empty curve")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    rungs = sorted(curve["spp"].unique())
    for index, spp in enumerate(rungs):
        rows = curve[curve["spp"] == spp].sort_values("faces_after", na_position="last")
        colour = SERIES_COLORS[index % len(SERIES_COLORS)]
        ax.plot(rows["faces_after"], rows["image_delta"], marker="o", color=colour, label=f"spp {int(spp)}")
        floor = rows["noise_floor"].max()
        if pd.notna(floor) and floor > 0:
            ax.axhline(float(floor) * detect_ratio, color=colour, linestyle=":", linewidth=1.0, label=f"detect floor spp {int(spp)} ({float(floor) * detect_ratio:.4f})")
        for row in rows.itertuples():
            if pd.notna(row.faces_after):
                ax.annotate(str(row.level), (row.faces_after, row.image_delta), textcoords="offset points", xytext=(4, 4), fontsize=7, color=BODY_TEXT)
    ax.axhline(threshold, color=ACCENT, linestyle="--", linewidth=1.4, label=f"threshold {threshold}")
    ax.set_xscale("log")
    ax.set_xlabel("faces after decimation")
    ax.set_ylabel("image delta (mean |luma| difference)")
    ax.set_title("Fidelity against geometry")
    ax.legend(fontsize=7)
    ax = axes[1]
    for index, level in enumerate(curve["level"].unique()):
        rows = curve[curve["level"] == level].sort_values("spp")
        ax.plot(rows["spp"], rows["s_per_frame"], marker="o", color=SERIES_COLORS[index % len(SERIES_COLORS)], label=str(level))
    ax.set_xscale("log", base=2)
    ax.set_xlabel("samples per pixel")
    ax.set_ylabel("seconds per frame")
    ax.set_title("Render cost per rung")
    ax.legend(fontsize=7)
    if title:
        fig.suptitle(title, fontsize=12)
    return fig
