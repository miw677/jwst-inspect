#!/usr/bin/env python3
"""The executive brief's program figures, drawn from the sealed records of the perception, synthetic-data and autonomy work: the renderer-transfer matrix of the segmentation models, the scripted inspection gate across its flights, the behaviour-cloning validation and the synthetic-data factory's throughput.

Each figure is drawn on the project's dark palette with type sized for a printed page, and its sidecar records every plotted value with the sha256 of the record it came from.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def knob(name: str, default):
    return type(default)(os.environ.get(name, default))


BG, INK, ACCENT, GRID = knob("BRIEF_FIG_BG", "#121212"), knob("BRIEF_FIG_INK", "#e8e8e8"), knob("BRIEF_ACCENT", "#76b900"), knob("BRIEF_FIG_GRID", "#3a3a3a")
SECOND = knob("BRIEF_FIG_SECOND", "#4aa3df")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def style():
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.edgecolor": GRID, "grid.color": GRID, "font.size": knob("BRIEF_FIG_FONT_PT", 15), "axes.titlesize": knob("BRIEF_FIG_TITLE_PT", 17), "axes.titleweight": "bold"})


def save(fig, out: Path, values: dict, sources: list[Path]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=knob("BRIEF_FIG_DPI", 200), bbox_inches="tight")
    plt.close(fig)
    sidecar = {"schema": "brief-program-figure-v1", "figure": out.name, "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "values": values,
               "sources": [{"path": str(p), "sha256": sha256(p)} for p in sources], "figure_sha256": sha256(out)}
    out.with_suffix(".sidecar.json").write_text(json.dumps(sidecar, indent=1) + "\n")
    print(f"[FIGURE] {out} values={json.dumps(values)[:300]}", flush=True)


def perception(arm: Path, out: Path) -> None:
    """Core-class mIoU of the raster-trained and real-time-trained segmentation models on the same test views under each renderer."""
    columns = [("raster_em", "Rasterized"), ("rt", "RTX Real-Time"), ("pt", "RTX path traced")]
    rows = [("tier1_seed1", "Trained on rasterized"), ("tier2_seed1", "Trained on RTX Real-Time")]
    grid, sources, frames = np.zeros((len(rows), len(columns))), [], set()
    for j, (key, _) in enumerate(columns):
        path = arm / f"r2p_deeplab_{key}" / "summary.json"
        summary = json.loads(path.read_text())
        sources.append(path)
        frames.add(summary["n_test_frames"])
        for i, (model, _) in enumerate(rows):
            grid[i, j] = summary["models"][model]["mIoU_core"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    image = ax.imshow(grid, cmap="viridis", vmin=0.3, vmax=0.9)
    for i in range(len(rows)):
        for j in range(len(columns)):
            ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", fontsize=22, fontweight="bold", color="#121212" if grid[i, j] > 0.62 else INK)
    ax.set_xticks(range(len(columns)), [c for _, c in columns])
    ax.set_yticks(range(len(rows)), [r for _, r in rows])
    ax.set_xlabel(f"Rendered by ({frames.pop()} held-out views each)")
    bar = fig.colorbar(image, ax=ax, fraction=0.03)
    bar.set_label("Core-component mIoU")
    save(fig, out, {"rows": [r for _, r in rows], "columns": [c for _, c in columns], "mIoU_core": grid.round(4).tolist()}, sources)


def gate(root: Path, out: Path) -> None:
    """Coverage and standoff error of every scripted flight of the credibility gate, per scene."""
    per_scene: dict[str, dict[str, list]] = {}
    sources = []
    for path in sorted(root.glob("runs/*/gate.json")):
        record = json.loads(path.read_text())
        scene = path.parent.name.rsplit("-", 1)[0]
        row = per_scene.setdefault(scene, {"coverage": [], "standoff_mae_m": [], "limit_m": [], "green": 0, "flights": 0, "events": 0, "aborts": 0, "aborts_ok": 0})
        row["flights"] += 1
        row["green"] += int(bool(record["gate_green"]))
        row["events"] += sum(int(record[k]) for k in ("keepout_violation_count", "corridor_violation_count", "velocity_violation_count", "angular_velocity_violation_count", "outside_range_count", "collision_count"))
        # an abort flight retreats instead of surveying, so only nominal flights carry coverage and standoff
        if record.get("nominal_episode_count"):
            row["coverage"].append(float(record["min_nominal_coverage"]))
            row["standoff_mae_m"].append(float(record["mean_standoff_mae_m"]))
            row["limit_m"].append(float(record["standoff_limit_m"]))
        if record.get("abort_episode_count"):
            row["aborts"] += int(record["abort_episode_count"])
            row["aborts_ok"] += round(float(record["abort_success_rate"]) * int(record["abort_episode_count"]))
        sources.append(path)
    names = {"jwst": "JWST twin", "simple": "Simple target"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"wspace": 0.4})
    for k, (_scene, row) in enumerate(sorted(per_scene.items())):
        x = np.full(len(row["coverage"]), k) + np.random.default_rng(50).uniform(-0.12, 0.12, len(row["coverage"]))
        axes[0].scatter(x, row["coverage"], s=22, color=ACCENT if k == 0 else SECOND, alpha=0.85)
        y = np.full(len(row["standoff_mae_m"]), k) + np.random.default_rng(51).uniform(-0.12, 0.12, len(row["standoff_mae_m"]))
        axes[1].scatter(np.asarray(row["standoff_mae_m"]) * 100, y, s=22, color=ACCENT if k == 0 else SECOND, alpha=0.85)
    axes[0].axhline(0.95, color=INK, linestyle="--", linewidth=1.2)
    axes[0].text(-0.45, 0.951, "coverage floor 0.95", va="bottom", ha="left", fontsize=12)
    axes[0].set_xlim(-0.5, len(per_scene) - 0.5)
    axes[0].set_xticks(range(len(per_scene)), [names.get(s, s) for s in sorted(per_scene)])
    axes[0].set_ylabel("Surface coverage per nominal flight")
    axes[0].set_ylim(0.94, 1.002)
    axes[0].grid(axis="y")
    axes[1].set_yticks(range(len(per_scene)), [names.get(s, s) for s in sorted(per_scene)])
    axes[1].set_xlabel("Standoff error per flight, cm")
    axes[1].grid(axis="x")
    values = {scene: {"flights": row["flights"], "gate_green": row["green"], "safety_events": row["events"], "aborts_ok": row["aborts_ok"], "aborts": row["aborts"],
                      "coverage_min": min(row["coverage"]), "coverage_max": max(row["coverage"]), "standoff_mae_mean_m": float(np.mean(row["standoff_mae_m"])), "standoff_mae_worst_m": max(row["standoff_mae_m"]),
                      "standoff_limit_m": min(row["limit_m"])} for scene, row in per_scene.items()}
    save(fig, out, values, sources)


def cloning(comparison: Path, out: Path) -> None:
    """Validation scenarios each policy flew within every limit, from the behaviour-cloning comparison."""
    record = json.loads(comparison.read_text())
    labels = {"teacher": "Scripted teacher", "original_bc": "Cloned, before DAgger", "bc": "Cloned, after DAgger"}
    rows = []
    for key in ("teacher", "original_bc", "bc"):
        episodes = record["aggregate"][key]["episodes"]
        rows.append((labels[key], sum(1 for e in episodes if e.get("feasible")), len(episodes)))
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for i, (_label, ok, total) in enumerate(rows):
        ax.barh(i, ok, color=ACCENT if ok == total else SECOND)
        ax.text(ok - 0.5, i, f"{ok} of {total}", va="center", ha="right", fontsize=16, fontweight="bold", color="#121212")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, rows[0][2])
    ax.set_xlabel("Validation scenarios flown within every limit")
    save(fig, out, {"rows": [{"policy": r[0], "within_limits": r[1], "scenarios": r[2]} for r in rows], "limits": record["limits"]}, [comparison])


def factory(results: Path, out: Path) -> None:
    """Paired real-time and path-traced frames per second of the synthetic-data factory against its worker count, with the card's mean utilization."""
    rows = list(csv.DictReader(results.open()))
    rows.sort(key=lambda r: int(r["slices"]))
    per_card = knob("BRIEF_FIG_SLICES_PER_CARD", 32)
    share = lambda n: "full card" if n >= per_card else f"1/{per_card // n} of a card"  # noqa: E731
    labels = [f"{r['label'].split()[-2]} {r['label'].split()[-1].lower()}\n{share(int(r['slices']))}" for r in rows]
    fps = [float(r["generation_throughput_fps"]) for r in rows]
    util = [float(r["gpu_util_mean_pct"]) for r in rows]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(range(len(rows)), fps, color=[SECOND] * (len(rows) - 1) + [ACCENT])
    for i, (f, u) in enumerate(zip(fps, util, strict=True)):
        ax.text(i, f + max(fps) * 0.02, f"{f:.3f} frames/s\nGPU {u:.0f}%", ha="center", va="bottom", fontsize=14)
    ax.set_xticks(range(len(rows)), labels)
    ax.set_ylabel("Paired frames per second")
    ax.set_ylim(0, max(fps) * 1.35)
    ax.grid(axis="y")
    save(fig, out, {"rows": [{"label": r["label"], "slices": int(r["slices"]), "fps": float(r["generation_throughput_fps"]), "gpu_util_mean_pct": float(r["gpu_util_mean_pct"]),
                              "completed_frames": int(r["completed_frames"]), "elapsed_s": float(r["elapsed_s"])} for r in rows], "speedup_vs_one_worker": fps[-1] / fps[0]}, [results])


def damage(gallery: Path, out: Path) -> None:
    """The damaged view of each drawn damage family from the published damage gallery, its panels found by their extent on the dark ground, enlarged and captioned from the gallery's own record."""
    from PIL import Image

    record = json.loads(gallery.with_suffix(".sidecar.json").read_text())
    picture = np.asarray(Image.open(gallery).convert("RGB")).astype(int)
    content = np.abs(picture - picture[2, 2]).sum(axis=2) > knob("BRIEF_FIG_PANEL_CONTRAST", 30)

    def runs(profile, threshold):
        on, out_runs, start = profile > threshold, [], None
        for i, flag in enumerate(on):
            if flag and start is None:
                start = i
            if not flag and start is not None:
                out_runs.append((start, i))
                start = None
        if start is not None:
            out_runs.append((start, len(on)))
        return [r for r in out_runs if r[1] - r[0] > knob("BRIEF_FIG_PANEL_MIN_PX", 100)]

    columns, rows = runs(content.mean(axis=0), 0.3), runs(content.mean(axis=1), 0.15)
    if len(columns) != 3 or len(rows) != len(record["views"]):
        raise SystemExit(f"damage gallery layout: {len(columns)} panel columns and {len(rows)} rows for {len(record['views'])} views")
    names = {"micrometeoroid_crater": "Micrometeoroid crater", "film_perforation": "Sunshield perforation", "membrane_or_panel_tear": "Sunshield tear"}
    fig, axes = plt.subplots(1, len(rows), figsize=(15, 5.6))
    values = []
    for ax, (y0, y1), view in zip(axes, rows, record["views"], strict=True):
        x0, x1 = columns[1]
        ax.imshow(picture[y0:y1, x0:x1].astype(np.uint8), interpolation="lanczos")
        ax.set_axis_off()
        title = f"{names.get(view['family_class'], view['family_class'])}\nseen from {view['range_m']:.1f} m"
        ax.set_title(title, fontsize=15, fontweight="normal")
        values.append({"family": view["family_class"], "location": view["location"], "range_m": view["range_m"], "panel_px": [x0, y0, x1, y1]})
    save(fig, out, {"panels": values}, [gallery, gallery.with_suffix(".sidecar.json")])


FAMILY_NAMES = {"micrometeoroid_crater": "Mirror crater", "film_perforation": "Sunshield perforation", "membrane_or_panel_tear": "Sunshield tear"}


def thermal(run: Path, out_counts: Path, out_windows: Path) -> None:
    """The damage study's thermal verdicts at the site range: sites each lens confirms per family, and the windows of the perforations only the thermal zoom confirms beside the strongest tear."""
    tables = run / "tables"
    wide, zoom, truth = (list(csv.DictReader((tables / name).open())) for name in ("lwir_verdicts.csv", "zoom_verdicts.csv", "truth_check.csv"))
    size = {r["anomaly_key"]: float(r["characteristic_size_m"]) for r in truth}
    site = lambda rows: {r["anomaly_key"]: r for r in rows if r["distance"] == "site"}  # noqa: E731
    wide, zoom = site(wide), site(zoom)
    yes = lambda r: r["observable"] == "True"  # noqa: E731
    families = [f for f in FAMILY_NAMES if any(r["family_class"] == f for r in zoom.values())]
    counts = {f: {"sites": sum(r["family_class"] == f for r in zoom.values()), "wide": sum(yes(wide[k]) for k, r in zoom.items() if r["family_class"] == f),
                  "zoom": sum(yes(r) for r in zoom.values() if r["family_class"] == f)} for f in families}
    range_m = float(next(iter(zoom.values()))["range_m"])
    lens = {name: float(next(iter(rows.values()))["focal_length_m"]) * 1e3 for name, rows in (("wide", wide), ("zoom", zoom))}
    fig, ax = plt.subplots(figsize=(12, 4.6))
    x = np.arange(len(families))
    for offset, name, color, label in ((-0.2, "wide", SECOND, f"Wide thermal camera, {lens['wide']:.1f} mm"), (0.2, "zoom", ACCENT, f"Thermal zoom, {lens['zoom']:.1f} mm")):
        heights = [counts[f][name] for f in families]
        ax.bar(x + offset, heights, width=0.38, color=color, label=label)
        for xi, h, f in zip(x + offset, heights, families, strict=True):
            ax.text(xi, h + 0.15, f"{h} of {counts[f]['sites']}", ha="center", va="bottom", fontsize=14, fontweight="bold")
    ax.set_xticks(x, [FAMILY_NAMES[f] for f in families])
    ax.set_ylabel(f"Sites confirmed at {range_m:.0f} m")
    ax.set_ylim(0, max(c["sites"] for c in counts.values()) + 1.5)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y")
    sources = [tables / "lwir_verdicts.csv", tables / "zoom_verdicts.csv", tables / "truth_check.csv"]
    save(fig, out_counts, {"range_m": range_m, "focal_length_mm": lens, "families": counts}, sources)
    # the windows show what the counts mean: perforations the zoom confirms and the wide camera does not, strongest first, and the strongest tear for scale
    rows = knob("BRIEF_FIG_THERMAL_ROWS", 4)
    margin = lambda r: float(r["margin"]) if r["margin"] not in ("", "nan") else 0.0  # noqa: E731
    only_zoom = sorted((k for k, r in zoom.items() if r["family_class"] == "film_perforation" and yes(r) and not yes(wide[k])), key=lambda k: -margin(zoom[k]))
    tear = max((k for k, r in zoom.items() if r["family_class"] == "membrane_or_panel_tear"), key=lambda k: margin(zoom[k]))
    picked = [*only_zoom[: rows - 1], tear]
    # every temperature panel spans the zoom's own window; the change panel crops to the pixels around the site, where a perforation smaller than one pixel shows
    crop_px = knob("BRIEF_FIG_THERMAL_CHANGE_HALF_PX", 6)
    fig, axes = plt.subplots(len(picked), 3, figsize=(15, 4.6 * len(picked)), gridspec_kw={"wspace": 0.5})
    values = []
    for r, (row_axes, key) in enumerate(zip(axes, picked, strict=True)):
        windows = {name: np.load(run / "pairs" / table[key]["window_file"]) for name, table in (("wide", wide), ("zoom", zoom))}
        half_mm = float(windows["zoom"]["pixel_m"]) * windows["zoom"]["combined"].shape[0] / 2 * 1e3
        extent = lambda w: [-float(w["pixel_m"]) * w["combined"].shape[1] / 2 * 1e3, float(w["pixel_m"]) * w["combined"].shape[1] / 2 * 1e3,  # noqa: E731
                            -float(w["pixel_m"]) * w["combined"].shape[0] / 2 * 1e3, float(w["pixel_m"]) * w["combined"].shape[0] / 2 * 1e3]
        lo, hi = np.nanpercentile(windows["zoom"]["combined"], [2, 98])
        for ax, name in zip(row_axes[:2], ("wide", "zoom"), strict=True):
            image = ax.imshow(windows[name]["combined"], cmap="inferno", vmin=lo, vmax=hi, extent=extent(windows[name]), interpolation="nearest")
            ax.set_xlim(-half_mm, half_mm)
            ax.set_ylim(-half_mm, half_mm)
        fig.colorbar(image, ax=row_axes[1], fraction=0.046).set_label("Apparent K")
        w = windows["zoom"]
        cy, cx = (int(round(v)) for v in w["centre_px"])
        # a site larger than the crop keeps its whole extent in view
        half_px = max(crop_px, int(np.ceil(size[key] / float(w["pixel_m"]))))
        change = (w["combined"] - w["healthy"])[max(cy - half_px, 0) : cy + half_px + 1, max(cx - half_px, 0) : cx + half_px + 1]
        span = float(np.nanmax(np.abs(change))) or 1.0
        crop_mm = float(w["pixel_m"]) * 1e3 * (half_px + 0.5)
        image = row_axes[2].imshow(change, cmap="RdBu_r", vmin=-span, vmax=span, extent=[-crop_mm, crop_mm, -crop_mm, crop_mm], interpolation="nearest")
        fig.colorbar(image, ax=row_axes[2], fraction=0.046).set_label("Change, K")
        if r == 0:
            row_axes[0].set_title(f"Wide thermal camera\n{float(windows['wide']['pixel_m']) * 1e3:.1f} mm per pixel", fontsize=15)
            row_axes[1].set_title(f"Thermal zoom\n{float(w['pixel_m']) * 1e3:.1f} mm per pixel", fontsize=15)
            row_axes[2].set_title("Thermal zoom, change\nfrom the healthy surface", fontsize=15)
        family = zoom[key]["family_class"]
        verdict = "zoom confirms, wide confirms" if yes(wide[key]) else "zoom confirms, wide misses"
        row_axes[0].set_ylabel(f"{FAMILY_NAMES[family]}, {size[key] * 1e3:.1f} mm\n{verdict}", fontsize=14)
        values.append({"family": family, "size_m": size[key], "zoom_margin": margin(zoom[key]), "wide_margin": margin(wide[key]), "zoom_observable": yes(zoom[key]), "wide_observable": yes(wide[key]),
                       "change_span_k": span, "windows": {name: table[key]["window_file"] for name, table in (("wide", wide), ("zoom", zoom))}})
    for ax in axes[-1]:
        ax.set_xlabel("mm from the site")
    save(fig, out_windows, {"range_m": range_m, "rows": values, "rule": "perforations the thermal zoom confirms and the wide camera does not, by zoom margin, then the tear with the largest zoom margin"},
         [*sources, *(run / "pairs" / v["windows"][n] for v in values for n in ("wide", "zoom"))])


def live_thermal(snapshots: list[Path], out: Path) -> None:
    """The live session's thermal snapshots, one panel per target, in apparent temperature over the display range the session colours its own view with."""
    floor = knob("BRIEF_FIG_LWIR_MIN_HIT", 1000)
    fig, axes = plt.subplots(len(snapshots), 1, figsize=(12, 7.4 * len(snapshots)))
    axes = np.atleast_1d(axes)
    values, sources = [], []
    for ax, folder in zip(axes, snapshots, strict=True):
        record = json.loads((folder / "sidecar.json").read_text())
        if int(record["hit_pixels"]) < floor:
            raise SystemExit(f"{folder}: {record['hit_pixels']} hit pixels, under the BRIEF_FIG_LWIR_MIN_HIT floor of {floor}; the snapshot did not see the target")
        kelvin = np.load(folder / "apparent_k.npy")
        lo, hi = record["display_k"]
        image = ax.imshow(kelvin, cmap="inferno", vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(f"{record['target']} through the thermal zoom at {record['range_m']:.0f} m", fontsize=17)
        fig.colorbar(image, ax=ax, fraction=0.035).set_label("Apparent temperature, K")
        values.append({"target": record["target"], "optics": record["optics"], "range_m": record["range_m"], "hit_pixels": record["hit_pixels"], "display_k": [lo, hi],
                       "apparent_k_range_over_hit": record.get("apparent_k_range_over_hit"), "track_status": record.get("track_status"), "snapshot": folder.name})
        sources += [folder / "sidecar.json", folder / "apparent_k.npy"]
    save(fig, out, {"panels": values}, sources)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raster-arm", type=Path, required=True, help="the sealed raster-arm comparison record")
    parser.add_argument("--gate", type=Path, required=True, help="the sealed scripted-gate flight set")
    parser.add_argument("--cloning", type=Path, required=True, help="the behaviour-cloning comparison.json")
    parser.add_argument("--factory", type=Path, required=True, help="the published factory results.csv")
    parser.add_argument("--damage-gallery", type=Path, required=True, help="the published damage gallery image, its sidecar beside it")
    parser.add_argument("--thermal-run", type=Path, required=True, help="the damage study run holding tables/ and pairs/ with its thermal verdicts and windows")
    parser.add_argument("--live-thermal", type=Path, nargs="*", default=[], help="the live session's thermal snapshot folders, one per target")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    style()
    if args.live_thermal:
        live_thermal(args.live_thermal, args.out_dir / "thermal_live.png")
    thermal(args.thermal_run, args.out_dir / "thermal_confirmation.png", args.out_dir / "thermal_windows.png")
    perception(args.raster_arm, args.out_dir / "perception_transfer.png")
    gate(args.gate, args.out_dir / "autonomy_gate.png")
    cloning(args.cloning, args.out_dir / "behaviour_cloning.png")
    factory(args.factory, args.out_dir / "factory_throughput.png")
    damage(args.damage_gallery, args.out_dir / "damage_families.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
