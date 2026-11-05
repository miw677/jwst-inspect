#!/usr/bin/env python3
"""Build the appendix figures of a weekly status report from retained renders and notebook figures, with a sidecar manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


def digest(path: Path) -> str:
    """SHA-256 of one file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            hasher.update(block)
    return hasher.hexdigest()


def source_access(path: Path) -> str:
    """Published when the source sits under a root every member can read, otherwise a private capture of the account that took it."""
    roots = [Path(r) for r in knob("DT_REPORT_PUBLISHED_ROOTS", "/data/shared/assets:/data/groups/digital_twin").split(":") if r]
    return "published" if any(Path(path).resolve().is_relative_to(root) for root in roots) else "private capture"


def load_rgb(path: Path, crop: list[float] | None = None) -> Image.Image:
    """Open one source image as RGB, optionally cropped to a [left, top, right, bottom] box in image fractions."""
    image = Image.open(path).convert("RGB")
    if crop:
        left, top, right, bottom = (float(v) for v in crop)
        if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0):
            raise ValueError(f"crop {crop} for {path} is not a box inside [0, 1]")
        image = image.crop((round(left * image.width), round(top * image.height), round(right * image.width), round(bottom * image.height)))
    return image


def scaled_font(font: ImageFont.ImageFont, width: int, frac: float | None = None) -> ImageFont.ImageFont:
    """The label font grown to a share of the tile width (the figure's `label_frac`, else DT_REPORT_FIG_LABEL_FRAC), never below its configured size, so labels on full-resolution frames stay legible once the grid is scaled to the report width."""
    frac = float(frac if frac is not None else knob("DT_REPORT_FIG_LABEL_FRAC", "0.046"))
    if not frac or not hasattr(font, "font_variant"):
        return font
    return font.font_variant(size=max(font.size, round(frac * width)))


def label_tile(image: Image.Image, text: str, font: ImageFont.ImageFont) -> Image.Image:
    """Return the tile with a one-line label strip above it."""
    size = getattr(font, "size", 0)
    strip = max(int(knob("DT_REPORT_FIG_LABEL_PX", "34")), round(size * 1.5))
    out = Image.new("RGB", (image.width, image.height + strip), (24, 24, 24))
    out.paste(image, (0, strip))
    ImageDraw.Draw(out).text((max(8, size // 4), max(8, size // 5)), text, fill=(118, 185, 0), font=font)
    return out


def device_module():
    """CuPy on the granted GPU when DT_REPORT_FIG_DEVICE is cuda, numpy when it is cpu; a cuda request without a visible device stops the build."""
    wanted = knob("DT_REPORT_FIG_DEVICE", "cuda")
    if wanted == "cpu":
        return np, "cpu"
    import cupy

    if cupy.cuda.runtime.getDeviceCount() < 1:
        raise SystemExit("DT_REPORT_FIG_DEVICE=cuda but detected devices=0 (configured cuda); run inside a GPU grant or set DT_REPORT_FIG_DEVICE=cpu")
    props = cupy.cuda.runtime.getDeviceProperties(0)
    return cupy, f"cuda:{props['name'].decode()} {props['totalGlobalMem'] / 2**30:.1f} GiB"


def difference_panel(path_a: Path, path_b: Path, gain: float, crop: list[float] | None, xp) -> tuple[Image.Image, dict]:
    """Colour the per-pixel brightness difference of two retained frames, scaled by gain, and measure it."""
    a, b = (xp.asarray(np.asarray(load_rgb(p, crop), dtype=np.float32)) for p in (path_a, path_b))
    if a.shape != b.shape:
        raise ValueError(f"difference of {path_a} {a.shape} and {path_b} {b.shape}: frames differ in size")
    levels = xp.abs(a - b).max(axis=2)
    luma = xp.abs((a - b) @ xp.asarray([0.2126, 0.7152, 0.0722], dtype=xp.float32)) / 255.0
    index = xp.clip(xp.rint(luma * gain * 255.0), 0, 255).astype(xp.int32)
    from matplotlib import colormaps

    lut = xp.asarray((colormaps[knob("DT_REPORT_FIG_DIFF_CMAP", "magma")](np.linspace(0.0, 1.0, 256))[:, :3] * 255).round().astype(np.uint8))
    rgb = lut[index]
    rgb = rgb if xp is np else xp.asnumpy(rgb)
    stats = {"a": str(path_a), "b": str(path_b), "gain": gain, "max_levels": int(levels.max()), "changed_px_share": round(float((levels > 0).mean()), 6), "px": [int(a.shape[1]), int(a.shape[0])]}
    return Image.fromarray(rgb), stats


def grid(tiles: list[Image.Image], columns: int) -> Image.Image:
    """Pack equally sized tiles into a grid."""
    width, height = tiles[0].size
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * width, rows * height), (18, 18, 18))
    for index, tile in enumerate(tiles):
        sheet.paste(tile.resize((width, height)), ((index % columns) * width, (index // columns) * height))
    return sheet


def colorize_ids(mask: np.ndarray, id_to_label: dict | None = None) -> tuple[Image.Image, list[tuple[int, str, tuple[int, int, int]]]]:
    """Map an integer id mask to categorical colours; background stays black."""
    ids = [int(v) for v in np.unique(mask) if int(v) != 0]
    palette = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200), (128, 0, 0), (170, 255, 195), (128, 128, 0), (255, 215, 180), (0, 0, 128), (128, 128, 128)]
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    legend = []
    for index, value in enumerate(ids):
        colour = palette[index % len(palette)] if id_to_label else tuple(int(c) for c in np.random.default_rng(value).integers(60, 255, 3))
        rgb[mask == value] = colour
        if id_to_label:
            legend.append((value, str(id_to_label.get(str(value), {}).get("class", value)), colour))
    return Image.fromarray(rgb), legend


def build_buffers(spec: dict, font: ImageFont.ImageFont) -> tuple[Image.Image, list[Path]]:
    """Compose rgb, normals, semantic and instance buffers of one captured view into one figure."""
    view_dir = Path(spec["view_dir"])
    view = spec["view"]
    labels = json.loads((view_dir / f"{view}.labels.json").read_text(encoding="utf-8"))
    if "spp" not in spec:
        sidecar = view_dir / f"{view}.sidecar.json"
        spec = {**spec, "spp": json.loads(sidecar.read_text(encoding="utf-8"))["total_spp"]}
    id_to_label = labels["annotators"]["semantic_segmentation"]["idToLabels"]
    rgb = load_rgb(view_dir / f"{view}__rgb.png")
    normals = load_rgb(view_dir / f"{view}__normals.png")
    semantic_mask = np.array(Image.open(view_dir / f"{view}__semantic_segmentation.png"))
    instance_mask = np.array(Image.open(view_dir / f"{view}__instance_segmentation.png"))
    semantic, legend = colorize_ids(semantic_mask, id_to_label)
    instance, _ = colorize_ids(instance_mask)
    draw = ImageDraw.Draw(semantic)
    for row, (_, name, colour) in enumerate(legend):
        y = 12 + row * 30
        draw.rectangle([12, y, 40, y + 20], fill=colour)
        draw.text((48, y), name, fill=(240, 240, 240), font=font)
    tiles = [
        label_tile(rgb, f"rgb: path traced, {spec['spp']} samples per pixel", font),
        label_tile(normals, "normals: surface direction per pixel", font),
        label_tile(semantic, f"semantic segmentation: {len(legend)} classes present", font),
        label_tile(instance, f"instance segmentation: {len(np.unique(instance_mask)) - 1} instances", font),
    ]
    sources = [view_dir / f"{view}__{name}.png" for name in ("rgb", "normals", "semantic_segmentation", "instance_segmentation")] + [view_dir / f"{view}.labels.json"]
    if (view_dir / f"{view}.sidecar.json").is_file():
        sources.append(view_dir / f"{view}.sidecar.json")
    return grid(tiles, 2), sources


def leak_family(scene: str) -> str:
    """The damage family a leak-check row belongs to, from its published scene label."""
    for prefix, family in (("combined", "Combined scenes"), ("crater", "Craters"), ("perforation_a", "Perforations, site A"), ("perforation_b", "Perforations, site B"), ("tear", "Tears"), ("figure", "Segment figure")):
        if scene.startswith(prefix):
            return family
    raise ValueError(f"leak-check scene {scene} matches no damage family")


def leak_check_chart(spec: dict) -> tuple[Image.Image, dict]:
    """Chart a published leak check: per damage family, each checked render's worst count of pixels changed beyond its damage patch, against the allowance and an optional earlier count."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    rows = pd.read_csv(spec["source"])
    rows["family"] = rows["scene"].map(leak_family)
    order = list(dict.fromkeys(rows["family"]))
    allowed = sorted(set(rows["allowed_px"]))
    if len(allowed) != 1:
        raise ValueError(f"{spec['source']} carries several allowances {allowed}; the chart draws one line")
    rng = np.random.default_rng(int(knob("DT_REPORT_FIG_SEED", "50")))
    size = [float(v) for v in knob("DT_REPORT_CHART_INCHES", "10,4.8").split(",")]
    fig, ax = plt.subplots(figsize=size, dpi=int(knob("DT_REPORT_CHART_DPI", "160")))
    labels = []
    for y, family in enumerate(order):
        values = rows.loc[rows["family"] == family, "worst_px"].to_numpy(float)
        ax.scatter(values, y + rng.uniform(-0.18, 0.18, values.size), s=46, color="#76b900", edgecolor="#2d4700", zorder=3)
        ax.annotate(f"worst {int(values.max()):,}", (max(values.max(), 1.0) * 1.8, y), va="center", fontsize=11)
        labels.append(f"{family} ({values.size})")
    ax.axvline(allowed[0], color="#444444", linestyle="--", linewidth=1.4, zorder=2)
    ax.annotate(f"allowance {int(allowed[0]):,}", (allowed[0], len(order) - 0.45), ha="center", fontsize=11, color="#444444")
    before = spec.get("before")
    if before:
        y = order.index(before["family"])
        ax.scatter([before["px"]], [y], marker="X", s=140, color="#c0392b", zorder=4)
        ax.annotate(before["label"], (before["px"], y - 0.32), ha="center", fontsize=11, color="#c0392b")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(-0.3, float(spec.get("x_max", 2e5)))
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_yticks(range(len(order)), labels, fontsize=12)
    ax.set_xlabel(spec["x_label"], fontsize=12)
    ax.grid(axis="x", color="#dddddd", zorder=0)
    fig.tight_layout()
    from io import BytesIO

    buffer = BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    stats = {"renders": int(len(rows)), "families": {f: int((rows["family"] == f).sum()) for f in order}, "worst_px": {f: int(rows.loc[rows["family"] == f, "worst_px"].max()) for f in order}, "allowed_px": int(allowed[0]), "status": sorted(set(rows["status"]))}
    return Image.open(BytesIO(buffer.getvalue())).convert("RGB"), stats


def detection_counts_chart(spec: dict) -> tuple[Image.Image, dict]:
    """Chart a damage-detection run's counts table: per range and damage family, how many sites each camera set finds, against the number of sites."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    rows = pd.read_csv(spec["source"])
    rows = rows[rows["preset_role"] == spec.get("preset_role", "family")]
    panels, families, bars = spec["panels"], spec["families"], spec["bars"]
    colours = ["#7f7f7f", "#76b900", "#4aa3df", "#f0a830"]
    size = [float(v) for v in knob("DT_REPORT_CHART_INCHES", "10,4.8").split(",")]
    fig, axes = plt.subplots(1, len(panels), figsize=size, dpi=int(knob("DT_REPORT_CHART_DPI", "160")), sharey=True)
    axes = np.atleast_1d(axes)
    width = 0.8 / len(bars)
    stats: dict = {}
    for ax, (distance, title) in zip(axes, panels.items(), strict=True):
        part = rows[rows["distance"] == distance].set_index("family_class")
        missing = [f for f in families if f not in part.index]
        if missing:
            raise ValueError(f"{spec['source']} has no {distance} row for {missing}")
        stats[distance] = {}
        for i, (column, label) in enumerate(bars.items()):
            values = [int(part.loc[f, column]) for f in families]
            xs = np.arange(len(families)) + (i - (len(bars) - 1) / 2) * width
            ax.bar(xs, values, width, color=colours[i % len(colours)], label=label, zorder=3)
            for x, v, f in zip(xs, values, families, strict=True):
                ax.annotate(f"{v}/{int(part.loc[f, 'sites'])}", (x, v), ha="center", va="bottom", fontsize=10, xytext=(0, 2), textcoords="offset points")
            stats[distance][column] = dict(zip(families, values, strict=True))
        stats[distance]["sites"] = {f: int(part.loc[f, "sites"]) for f in families}
        ax.set_title(title, fontsize=13)
        ax.set_xticks(range(len(families)), list(families.values()), fontsize=12)
        ax.grid(axis="y", color="#dddddd", zorder=0)
    axes[0].set_ylabel(spec["y_label"], fontsize=12)
    axes[0].set_ylim(0, max(int(rows["sites"].max()), 1) * 1.2)
    axes[0].legend(fontsize=10, loc="upper left")
    fig.tight_layout()
    from io import BytesIO

    buffer = BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    return Image.open(BytesIO(buffer.getvalue())).convert("RGB"), stats


CHARTS = {"leak_check": leak_check_chart, "detection_counts": detection_counts_chart}


def build_figure(spec: dict, out_dir: Path, max_width: int, font: ImageFont.ImageFont, devices: dict) -> dict:
    """Build one figure from its spec and return its manifest row."""
    kind = spec.get("kind", "copy")
    sources: list[Path]
    differences = []
    if kind == "copy":
        sources = [Path(spec["source"])]
        image = load_rgb(sources[0], spec.get("crop"))
    elif kind == "grid":
        sources, tiles = [], []
        for s in spec["tiles"]:
            # a diff tile shows where two retained frames differ, so a figure needs no derived image file
            if "diff" in s:
                if "xp" not in devices:
                    devices["xp"], devices["name"] = device_module()
                    print(f"[FIG] difference panels on {devices['name']}", flush=True)
                tile, stats = difference_panel(Path(s["diff"][0]), Path(s["diff"][1]), float(s["gain"]), s.get("crop"), devices["xp"])
                sources += [Path(p) for p in s["diff"]]
                differences.append(stats)
            else:
                tile = load_rgb(Path(s["path"]), s.get("crop"))
                sources.append(Path(s["path"]))
            tiles.append(tile)
        # tiles share one size before labelling (the figure's tile_px, else the first tile's), so every label prints at one size whatever its source resolution;
        # tile_resample nearest keeps each source pixel a visible block, so cameras of different resolution are compared without smoothing
        size = tuple(int(v) for v in spec["tile_px"]) if spec.get("tile_px") else tiles[0].size
        method = {"lanczos": Image.LANCZOS, "nearest": Image.NEAREST}[spec.get("tile_resample", "lanczos")]
        tiles = [tile if tile.size == size else tile.resize(size, method) for tile in tiles]
        tile_font = scaled_font(font, tiles[0].width, spec.get("label_frac"))
        tiles = [label_tile(tile, s["label"], tile_font) if s.get("label") else tile for tile, s in zip(tiles, spec["tiles"], strict=True)]
        image = grid(tiles, int(spec["columns"]))
    elif kind == "buffers":
        image, sources = build_buffers(spec, font)
    elif kind == "chart":
        # a chart is drawn from a published table, so the figure's source is the data itself
        image, chart_stats = CHARTS[spec["chart"]](spec)
        sources = [Path(spec["source"])]
        spec = {**spec, "shows": {**spec.get("shows", {}), "chart": chart_stats}}
    else:
        raise ValueError(f"unknown figure kind {kind}")
    if image.width > max_width:
        image = image.resize((max_width, round(image.height * max_width / image.width)), Image.LANCZOS)
    out = out_dir / spec["file"]
    temporary = out.with_suffix(".tmp.png")
    image.save(temporary, optimize=True)
    temporary.replace(out)
    row = {
        "file": spec["file"],
        "caption": spec["caption"],
        "role": spec.get("role", "report"),
        "kind": kind,
        "crop": spec.get("crop"),
        "px": [image.width, image.height],
        "bytes": out.stat().st_size,
        "sha256": digest(out),
        "sources": [{"path": str(s), "sha256": digest(s), "bytes": s.stat().st_size, "access": source_access(s)} for s in sources],
        "shows": {**spec.get("shows", {}), **({"differences": differences} if differences else {})},
    }
    if spec.get("purpose"):
        row["purpose"] = spec["purpose"]
    print(f"[FIG] {spec['file']} {image.width}x{image.height} {row['bytes']} bytes from {len(sources)} source(s)", flush=True)
    return row


def main() -> int:
    """Command-line entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path, help="figures_spec.json beside the report assets")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    out_dir = args.spec.parent
    max_width = int(knob("DT_REPORT_FIG_MAX_WIDTH", "1600"))
    font_path = knob("DT_REPORT_FIG_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(font_path, int(knob("DT_REPORT_FIG_FONT_PX", "20"))) if Path(font_path).is_file() else ImageFont.load_default()
    print(f"[FIG] building {len(spec['figures'])} figures for {spec['report']} into {out_dir} max_width={max_width}", flush=True)
    devices: dict = {}
    rows = [build_figure(figure, out_dir, max_width, font, devices) for figure in spec["figures"]]
    manifest = {
        "schema": "dt-weekly-status-figures-v1",
        "report": spec["report"],
        "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "max_width_px": max_width,
        "figures": rows,
    }
    out = out_dir / "figures_manifest.json"
    temporary = out.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    temporary.replace(out)
    total = sum(r["bytes"] for r in rows)
    print(f"[FIG] done figures={len(rows)} total_bytes={total} manifest={out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
