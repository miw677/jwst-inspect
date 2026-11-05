"""CP4 owner-review evidence for an anomaly scene: production render settings, cited reference images, the laboratory energy envelope, the side-by-side panel and the per-preset observability table."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import textwrap
from pathlib import Path
from typing import Any

import matplotlib.image as mpimg  # reference image reading
import matplotlib.pyplot as plt  # panel figure
import numpy as np  # crops and cross-sections
import pandas as pd  # observability table
from matplotlib.gridspec import GridSpec  # panel layout
from matplotlib.patches import Circle  # projected footprints on the crops


def _sha256(path: Path) -> str:
    """Digest of one file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render_settings(cost: pd.DataFrame, width: int, height: int, spp: int, source: str) -> dict:
    """Check every capture's sidecar against the camera-model resolution and the published preset's sample count."""
    widths, heights, samples = (sorted({int(v) for v in cost[col]}) for col in ("width", "height", "spp"))
    record = {"captures": int(len(cost)), "width": widths, "height": heights, "spp": samples, "expected": {"width": int(width), "height": int(height), "spp": int(spp)}, "spp_source": source}
    if widths != [int(width)] or heights != [int(height)] or samples != [int(spp)]:
        raise RuntimeError(f"capture settings {widths}x{heights} at {samples} spp differ from the production {width}x{height} at {spp} spp")
    return record


def reference_rows(sources_attempt: Path, names: list[str]) -> list[dict]:
    """The named reference images with their source, page, licence and digest from the sources attempt's table."""
    table = Path(sources_attempt) / "outputs/tables/reference_images.csv"
    rows = {row["image"]: row for row in csv.DictReader(table.open(encoding="utf-8", newline=""))}
    out = []
    for name in names:
        if name not in rows:
            raise RuntimeError(f"reference image {name} is not in {table}")
        row, path = rows[name], Path(sources_attempt) / "outputs/reference_images" / name
        digest = _sha256(path)
        if row.get("sha256") and row["sha256"] != digest:
            raise RuntimeError(f"reference image {path} digest {digest} differs from {table}: {row['sha256']}")
        page = row.get("page") or ""
        out.append({"image": name, "path": str(path), "source_id": row["source_id"], "page": str(int(float(page))) if page else "not paged", "meaning": row["meaning"], "licence": row["licence"],
                    "citation": row["citation"], "url": row.get("url") or None, "sha256": digest, "table": str(table)})
    return out


def _fact(rows: list[dict], source: str, fact: str) -> tuple[list[float], dict]:
    """Numeric values of one fact row."""
    match = [row for row in rows if row["source_id"] == source and row["fact"] == fact]
    if len(match) != 1:
        raise RuntimeError(f"facts table holds {len(match)} rows for {source}/{fact}")
    return [float(str(v).replace(" ", "")) for v in ast.literal_eval(match[0]["values"])], match[0]


def laboratory_energy_envelope(facts_csv: Path, source: str = "heaney_2010") -> dict:
    """Bound of projectile kinetic energy over the laboratory shot ranges: lightest grain at the lowest speed to heaviest at the highest."""
    rows = list(csv.DictReader(Path(facts_csv).open(encoding="utf-8", newline="")))
    (latex,), latex_row = _fact(rows, source, "latex_density")
    (iron,), iron_row = _fact(rows, source, "iron_density")
    sizes, size_row = _fact(rows, source, "size_range_um")
    speeds, speed_row = _fact(rows, source, "speed_range_kms")
    to_si = {"g/cm3": 1e3, "um": 1e-6, "km/s": 1e3}

    def energy(density: float, diameter_um: float, speed_kms: float) -> float:
        mass = density * to_si["g/cm3"] * math.pi / 6 * (diameter_um * to_si["um"]) ** 3
        return 0.5 * mass * (speed_kms * to_si["km/s"]) ** 2

    return {"source_id": source, "energy_min_j": energy(latex, min(sizes), min(speeds)), "energy_max_j": energy(iron, max(sizes), max(speeds)),
            "rule": "lightest projectile at the smallest size and lowest speed, heaviest at the largest size and highest speed; ranges are over all shots, so the envelope bounds, not lists, the shots",
            "facts": [{k: row[k] for k in ("fact", "values", "unit", "page")} for row in (latex_row, iron_row, size_row, speed_row)], "table": str(facts_csv)}


def _scale(extent_m: float) -> tuple[float, str]:
    """Display scale for a map extent."""
    return (1e3, "mm") if extent_m > 1e-4 else (1e6, "um")


def cross_section(height_m: np.ndarray, cell_m: float) -> pd.DataFrame:
    """Height along both map axes through the centre cell."""
    size = height_m.shape[0]
    centre = size // 2
    position = (np.arange(size) - (size - 1) / 2) * cell_m
    return pd.DataFrame({"position_m": position, "height_x_m": np.asarray(height_m[:, centre], dtype=float), "height_y_m": np.asarray(height_m[centre, :], dtype=float)})


def radial_mean(height_m: np.ndarray, cell_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Azimuthal mean height in one-cell radius bins of the map as given."""
    size = height_m.shape[0]
    position = (np.arange(size) - (size - 1) / 2) * cell_m
    radius = np.hypot(*np.meshgrid(position, position, indexing="ij"))
    bins = np.floor(radius / cell_m).astype(int).ravel()
    counts = np.bincount(bins)
    sums = np.bincount(bins, weights=np.asarray(height_m, dtype=float).ravel())
    keep = (counts > 0) & (np.arange(counts.size) * cell_m <= position.max())
    return (np.arange(counts.size)[keep] + 0.5) * cell_m, sums[keep] / counts[keep]


def panel(path: Path, render_root: Path, truth: dict, views: list[dict], presets: list[tuple[str, str]], cp4_views: list[str], crop_px: int, height_m: np.ndarray, extent_m: float, cell_m: float,
          damage_diameter_m: float, references: list[dict], envelope: dict, scene_energy_j: float, case: str, dpi: int) -> dict:
    """Draw the healthy and damaged crops per preset and range beside the crater height map, its cross-section and the cited reference images, and return the sidecar."""
    view_by_name = {view["name"]: view for view in views}
    columns = max(2 * len(cp4_views), len(references) + 1, 4)
    figure = plt.figure(figsize=(4.2 * columns, 4.0 * (len(presets) + 2.6)))
    grid = GridSpec(len(presets) + 2, columns, figure=figure, height_ratios=[1.0] * len(presets) + [1.1, 1.5])
    render_rows = []
    for row_index, (preset, label) in enumerate(presets):
        for view_index, view_name in enumerate(cp4_views):
            view = view_by_name[view_name]
            measured = truth["observability"][f"{preset}/{view_name}"]
            u, v = (int(round(c)) for c in measured["projected_center_px"])
            channel = measured["channels"]["render_rgb"]
            sidecars = {state: json.loads((render_root / f"{state}__{preset}__{view_name}.sidecar.json").read_text(encoding="utf-8")) for state in ("healthy", "damaged")}
            v0, u0 = max(v - crop_px, 0), max(u - crop_px, 0)
            window = (slice(v0, v + crop_px), slice(u0, u + crop_px))
            hdr = {state: np.load(render_root / sidecar["buffers"]["HdrColor"]["path"])[window][..., :3].astype(np.float64) for state, sidecar in sidecars.items()}
            rgb8_max = {state: int(np.load(render_root / sidecar["buffers"]["rgb"]["path"])[window][..., :3].max()) for state, sidecar in sidecars.items()}
            # the 8-bit capture at the sheet exposure is near black at the site, so each pair shares one linear scale to its own maximum
            pair_max = max(float(hdr["healthy"].max()), float(hdr["damaged"].max()))
            for state_index, state in enumerate(("healthy", "damaged")):
                crop = np.clip(hdr[state] / pair_max, 0.0, 1.0) ** (1 / 2.2) if pair_max > 0 else np.zeros_like(hdr[state])
                axis = figure.add_subplot(grid[row_index, 2 * view_index + state_index])
                axis.imshow(crop, interpolation="nearest")
                for diameter, colour in ((measured["relief_footprint"]["projected_footprint_px"], "#76b900"), (measured["projected_footprint_px"], "#d62728")):
                    axis.add_patch(Circle((u - u0, v - v0), max(diameter / 2, 0.5), fill=False, color=colour, lw=1.0, ls="--"))
                axis.set_title(f"{label}\n{view_name} {view['range_m']:.3g} m {state}, {measured['pixel_footprint_m'] * 1e3:.3g} mm/px\nHdrColor / pair max {pair_max:.3g}, RGB8 max {rgb8_max[state]}", fontsize=7)
                axis.set_xticks([])
                axis.set_yticks([])
                render_rows.append({"preset": preset, "label": label, "view": view_name, "state": state, "range_m": view["range_m"], "pixel_footprint_m": measured["pixel_footprint_m"],
                                    "crop_origin_px": [u0, v0], "crop_size_px": [int(crop.shape[1]), int(crop.shape[0])], "hdr_pair_max": pair_max, "hdr_crop_max": float(hdr[state].max()), "rgb8_crop_max": rgb8_max[state], "projected_center_px": measured["projected_center_px"],
                                    "coating_loss_footprint_px": measured["projected_footprint_px"], "relief_footprint_px": measured["relief_footprint"]["projected_footprint_px"],
                                    "coating_loss_status": measured["status"], "relief_status": measured["relief_footprint"]["status"], "site_max_rgb8": measured["site_change"]["site_max_rgb8"],
                                    "coating_loss_observable": channel["coating_loss_observable"], "relief_observable": channel["relief_observable"], "rgb_sidecar": f"{state}__{preset}__{view_name}.sidecar.json"})
    scale, unit = _scale(extent_m)
    ext = extent_m * scale
    map_row = len(presets)
    ax_map = figure.add_subplot(grid[map_row, 0])
    shown = ax_map.imshow(height_m.T * scale, origin="lower", extent=(-ext, ext, -ext, ext), cmap="viridis")
    figure.colorbar(shown, ax=ax_map, label=f"height {unit}")
    ax_map.set_title(f"{case} height map", fontsize=9)
    ax_map.set_xlabel(unit)
    section = cross_section(height_m, cell_m)
    ax_cut = figure.add_subplot(grid[map_row, 1:])
    ax_cut.plot(section.position_m * scale, section.height_x_m * scale, color="#76b900", label="cut along x through the centre")
    ax_cut.plot(section.position_m * scale, section.height_y_m * scale, color="#3a3a3a", lw=0.8, label="cut along y through the centre")
    profile_r_m, profile_m = radial_mean(height_m, cell_m)
    ax_cut.plot(profile_r_m * scale, profile_m * scale, color="#1f77b4", ls=":", label="azimuthal mean against radius")
    ax_cut.axhline(0, color="black", lw=0.5)
    pixel_bars = {}
    top = float(section[["height_x_m", "height_y_m"]].to_numpy().max()) * scale
    for view_name, colour in zip(cp4_views, ("#d62728", "#9467bd", "#8c564b"), strict=False):
        footprint = truth["observability"][f"{presets[0][0]}/{view_name}"]["pixel_footprint_m"]
        pixel_bars[view_name] = footprint
        level = top + 0.12 * ext * len(pixel_bars)
        ax_cut.plot([-footprint / 2 * scale, footprint / 2 * scale], [level, level], color=colour, lw=3, clip_on=True,
                    label=f"one pixel at {view_by_name[view_name]['range_m']:.3g} m: {footprint * 1e3:.3g} mm (clipped at the map edge)")
    ax_cut.set_xlim(-ext, ext)
    ax_cut.set_ylim(float(section[["height_x_m", "height_y_m"]].to_numpy().min()) * scale - 0.05 * ext, top + 0.12 * ext * (len(pixel_bars) + 1))
    ax_cut.set_aspect("equal", adjustable="box")
    ax_cut.set_xlabel(f"position {unit} (true aspect)")
    ax_cut.set_ylabel(f"height {unit}")
    ax_cut.set_title(f"{case} cross-section, damage diameter {damage_diameter_m * scale:.3g} {unit}", fontsize=9)
    ax_cut.legend(fontsize=7, loc="lower right")
    ref_row = len(presets) + 1
    for index, ref in enumerate(references):
        span = grid[ref_row, index] if index < len(references) - 1 else grid[ref_row, index:]
        axis = figure.add_subplot(span)
        axis.imshow(mpimg.imread(ref["path"]))
        axis.set_title(textwrap.fill(f"{ref['meaning']}. {ref['citation']}, page {ref['page']}. Licence: {ref['licence']}", 70 if index < len(references) - 1 else 140), fontsize=7)
        axis.axis("off")
    note = (f"Reference SEM and SPM craters are laboratory micro-craters: projectile energy bounded by {envelope['energy_min_j']:.2g} to {envelope['energy_max_j']:.2g} J over the {envelope['source_id']} shot ranges. "
            f"The scene crater is the C3-energy case {case} at {scene_energy_j:.3g} J. Compare morphology, not scale. Dashed circles: coating-loss (red) and relief (green) footprints projected at each range. "
            "Crops show the linear HdrColor buffer scaled per healthy and damaged pair to its maximum with display gamma 2.2; the 8-bit capture maximum in each crop is in its title.")
    figure.text(0.01, 0.003, note, fontsize=9, wrap=True)
    figure.tight_layout(rect=(0, 0.02, 1, 1))
    figure.savefig(path, dpi=dpi)
    return {"renders": render_rows, "cross_section": {"case": case, "cell_m": cell_m, "extent_m": extent_m, "depth_m": float(-section[["height_x_m", "height_y_m"]].to_numpy().min()),
                                                      "max_height_m": float(section[["height_x_m", "height_y_m"]].to_numpy().max()), "damage_diameter_m": damage_diameter_m, "pixel_footprint_m": pixel_bars},
            "references": references, "energy_envelope": envelope, "scene_energy_j": scene_energy_j, "note": note, "figure": figure}


def observability_table(channel_table: pd.DataFrame, roles: dict[str, str], render_exposure_s: float, camera_exposure_s: float) -> pd.DataFrame:
    """Coating-loss and relief footprints, contrast pixels and verdicts per preset, range and exposure, with the range channel."""
    geometry = {(row["preset"], row["view"]): row for row in channel_table[channel_table.channel == "render_rgb"].to_dict(orient="records")}
    rows = []
    for row in channel_table.to_dict(orient="records"):
        geo = geometry[(row["preset"], row["view"])]
        record = {"preset": row["preset"], "confounder": roles.get(row["preset"]), "view": row["view"], "range_m": row["range_m"], "quantity": geo["quantity"], "channel": row["channel"],
                  "coating_loss_footprint_px": geo["footprint_px"], "relief_footprint_px": geo["relief_footprint_px"], "resolvable_px": geo["resolvable_px"]}
        if row["channel"] == "range":
            verdict = "observable" if bool(row["coating_loss_observable"]) else ("dropout" if row["status"] == "dropout" else "not_observable")
            record.update({"exposure_s": None, "coating_loss_contrast_px": None, "relief_contrast_px": None, "coating_loss_verdict": verdict, "relief_verdict": verdict,
                           "range_true_delta_m": row["true_delta_m"], "range_sigma_m": row["sigma_m"], "range_snr": row["snr_single_sample"]})
        else:
            stops = 0.0 if row["channel"] == "render_rgb" else float(row["channel"].removeprefix("camera_ev"))
            record.update({"exposure_s": render_exposure_s if row["channel"] == "render_rgb" else camera_exposure_s * 2.0 ** stops, "coating_loss_contrast_px": row["contrast_pixels"],
                           "relief_contrast_px": row["relief_contrast_pixels"], "coating_loss_verdict": "observable" if bool(row["coating_loss_observable"]) else row["status"],
                           "relief_verdict": "observable" if bool(row["relief_observable"]) else row["relief_status"], "range_true_delta_m": None, "range_sigma_m": None, "range_snr": None})
        rows.append(record)
    return pd.DataFrame(rows)


def write_cross_section(path: Path, height_m: np.ndarray, cell_m: float) -> Path:
    """Write the centre cross-sections as CSV atomically."""
    tmp = Path(path).with_suffix(".csv.tmp")
    cross_section(height_m, cell_m).to_csv(tmp, index=False)
    tmp.replace(path)
    return Path(path)


def sidecar_payload(record: dict) -> dict[str, Any]:
    """The panel record without the figure handle."""
    return {k: v for k, v in record.items() if k != "figure"}
