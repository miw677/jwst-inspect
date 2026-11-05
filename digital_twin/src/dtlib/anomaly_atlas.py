"""Damage atlas of a combined anomaly scene: whole-observatory views and plan maps with every site marked by arrow and label, per-site visible and LWIR panels, each figure beside a sidecar of what it shows."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DPI = int(os.environ.get("DT_ATLAS_DPI", "120"))
DEPTH_TOL_M = float(os.environ.get("DT_ATLAS_DEPTH_TOL_M", "0.05"))  # a site is in view when the depth buffer's surface lies no closer than this short of it
STRETCH_PCT = tuple(float(v) for v in os.environ.get("DT_ATLAS_STRETCH_PCT", "0.5,99.5").split(","))  # display-only contrast stretch of the camera's fixed-exposure frames
DIFF_GAIN = float(os.environ.get("DT_ATLAS_DIFF_GAIN", "8"))  # display gain on the healthy-to-damaged difference
PLAN_POINTS = int(os.environ.get("DT_ATLAS_PLAN_POINTS", "60000"))  # mesh points drawn per plan view
LABEL_FONT = float(os.environ.get("DT_ATLAS_LABEL_FONT", "11"))
GAMMA = float(os.environ.get("DT_ATLAS_GAMMA", "0.7"))  # display gamma after the stretch
LIT_FRACTION = float(os.environ.get("DT_ATLAS_LIT_FRACTION", "0.01"))  # pixels brighter than this fraction of the frame maximum set the stretch
ZOOM_PX = int(os.environ.get("DT_ATLAS_ZOOM_PX", "48"))  # half width of the zoom window around a site, in camera pixels
LWIR_ZOOM_PX = int(os.environ.get("DT_ATLAS_LWIR_ZOOM_PX", "40"))  # half width of the LWIR window around a site, in thermal pixels
LWIR_SCALE_PCT = float(os.environ.get("DT_ATLAS_LWIR_SCALE_PCT", "99.5"))  # percentile of the absolute change that sets a full-frame colour scale
GALLERY_MARGIN = float(os.environ.get("DT_ATLAS_GALLERY_MARGIN", "1.6"))  # gallery crop half width as a multiple of the mask's half extent
GALLERY_MIN_PX = int(os.environ.get("DT_ATLAS_GALLERY_MIN_PX", "48"))  # smallest gallery crop half width, in camera pixels
AUDIT_RGB_LEVEL = float(os.environ.get("DT_AUDIT_RGB_LEVEL", "2"))  # healthy-to-damaged RGB change, in 8-bit levels, above which a pixel counts as changed
AUDIT_NORMAL_LEVEL = float(os.environ.get("DT_AUDIT_NORMAL_LEVEL", "1"))  # normals-buffer change, in 8-bit levels, above which a pixel counts as changed
AUDIT_DILATE_PX = int(os.environ.get("DT_AUDIT_DILATE_PX", "8"))  # mask dilation before a change counts as outside the damage
AUDIT_VIEWS = tuple(os.environ.get("DT_AUDIT_VIEWS", "closeup,diagnostic").split(","))
FACE = "#121212"
TEXT = "#e8e8e8"
COLORS = {"micrometeoroid_crater": "#76b900", "film_perforation": "#00b4ff", "membrane_or_panel_tear": "#ff8c00", "segment_figure": "#ff4fd8"}
SHORT = {"micrometeoroid_crater": "crater", "film_perforation": "perforation", "membrane_or_panel_tear": "tear", "segment_figure": "segment figure"}

try:
    import cupy as xp  # per-pixel stretch and differences on the allocated GPU
except ImportError:  # pragma: no cover - a login shell without CUDA
    xp = None


def to_host(a):
    """A device array back on the host, or the array itself."""
    return a.get() if hasattr(a, "get") else a


def stretch_limits(rgb: np.ndarray) -> tuple[float, float]:
    """Display stretch limits of an 8-bit frame: percentiles over its lit pixels, computed on the GPU when one is granted."""
    lib = xp or np
    a = lib.asarray(rgb[..., :3], dtype=lib.float32)
    lum = a.mean(axis=-1)
    lit = a[lum > LIT_FRACTION * float(lum.max())] if float(lum.max()) > 0 else a.reshape(-1, 3)
    lo, hi = (float(v) for v in lib.percentile(lit, list(STRETCH_PCT)))
    return lo, hi


def stretch(rgb: np.ndarray, limits: tuple[float, float] | None = None) -> np.ndarray:
    """Display-only stretch of an 8-bit frame then a gamma; pass one frame's limits to show a healthy and damaged pair on the same mapping."""
    lib = xp or np
    a = lib.asarray(rgb[..., :3], dtype=lib.float32)
    lo, hi = limits or stretch_limits(rgb)
    return to_host(lib.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) ** GAMMA)


def difference(healthy: np.ndarray, damaged: np.ndarray) -> np.ndarray:
    """Absolute healthy-to-damaged change, gained for display."""
    lib = xp or np
    d = lib.abs(lib.asarray(damaged[..., :3], dtype=lib.float32) - lib.asarray(healthy[..., :3], dtype=lib.float32)) / 255.0
    return to_host(lib.clip(d * DIFF_GAIN, 0, 1))


def camera(sidecar: dict):
    """World-to-pixel projection of one capture under the USD row-vector camera convention."""
    c2w = np.asarray(sidecar["camera_to_world"], dtype=float)
    w2c, k = np.linalg.inv(c2w), sidecar["camera_intrinsics"]

    def project(p):
        q = np.append(np.asarray(p, dtype=float), 1.0) @ w2c
        z = -q[2]
        return k["cx"] + k["fx"] * q[0] / z, k["cy"] - k["fy"] * q[1] / z, z

    return project, c2w[3, :3], k


def caption(row: dict) -> str:
    """Two-line label: key, type and size, then location."""
    size = float(row["characteristic_size_m"]) * 1e3
    size_text = f"{size:.3g} mm" if size >= 0.1 else f"{size * 1e3:.3g} um"
    return f"{row['anomaly_key']} {SHORT.get(row['family_class'], row['family_class'])} {size_text}\n{row['location']}"


def place_labels(points: list[tuple[float, float]], y_top: float, y_bottom: float, x_left: float, x_right: float, x_split: float) -> list[tuple[float, float]]:
    """Label anchors in two margin columns, each site to the side of the split it lies on, spread evenly from top to bottom in the order of the sites."""
    anchors = [None] * len(points)
    for left in (True, False):
        members = [i for i, p in enumerate(points) if (p[0] < x_split) == left]
        members.sort(key=lambda i: abs(points[i][1] - y_top))
        for slot, i in enumerate(members):
            anchors[i] = (x_left if left else x_right, y_top + (y_bottom - y_top) * (slot + 1) / (len(members) + 1))
    return anchors


def annotate(axis, points, rows, anchors, styles, texts=None):
    """Arrow from each label to its site with the family colour; dashed rings mark sites behind geometry."""
    for i, ((u, v), row, (ax, ay), style) in enumerate(zip(points, rows, anchors, styles, strict=True)):
        color = COLORS.get(row["family_class"], "#ffffff")
        axis.scatter([u], [v], s=260, facecolors="none", edgecolors=color, linewidths=2.0, linestyles=style)
        axis.annotate(texts[i] if texts else caption(row), (u, v), xytext=(ax, ay), textcoords="data", color=color, fontsize=LABEL_FONT, weight="bold",
                      ha="right" if ax < u else "left", va="center", annotation_clip=False,
                      arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.2, "shrinkB": 9, "mutation_scale": 12})


def legend(axis):
    """Family colours and ring meaning."""
    handles = [plt.Line2D([], [], marker="o", ls="", mfc="none", mec=c, mew=2, label=SHORT[f]) for f, c in COLORS.items()]
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="none", mec="#bbbbbb", mew=2, label="solid: in view; dashed: behind geometry"))
    axis.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=len(handles), frameon=False, labelcolor=TEXT, fontsize=LABEL_FONT)


def save(figure, path: Path, sidecar: dict) -> dict:
    """Write the figure and its sidecar atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=DPI, facecolor=FACE, bbox_inches="tight")
    plt.close(figure)
    target = path.parent / f"{path.stem}.sidecar.json"
    tmp = path.parent / f"{path.stem}.sidecar.json.tmp"
    tmp.write_text(json.dumps({"figure": path.name, **sidecar}, indent=2, default=float), encoding="utf-8")
    tmp.replace(target)
    print(f"[atlas] wrote {path.name} sites={len(sidecar.get('sites', []))}", flush=True)
    return {"figure": path.name, "sites": len(sidecar.get("sites", []))}


def overview(renders: Path, preset: str, rows: list[dict], out: Path, scene: str) -> dict:
    """Whole-observatory calibration capture of the damaged scene with every site's ring, arrow and label."""
    side = json.loads((renders / f"combined__{preset}__calibration.sidecar.json").read_text(encoding="utf-8"))
    rgb = plt.imread(renders / f"combined__{preset}__calibration__rgb.png")
    rgb = (rgb * 255).astype(np.uint8) if rgb.dtype != np.uint8 else rgb
    depth = np.load(renders / side["buffers"]["distance_to_camera"]["path"])
    project, eye, k = camera(side)
    image = stretch(rgb)
    pts, keep, styles, sites = [], [], [], []
    for row in rows:
        u, v, z = project([row["x_m"], row["y_m"], row["z_m"]])
        rng = float(np.linalg.norm(np.asarray([row["x_m"], row["y_m"], row["z_m"]], float) - eye))
        inside = z > 0 and 0 <= u < k["width"] and 0 <= v < k["height"]
        surface = float(depth[min(int(v), k["height"] - 1), min(int(u), k["width"] - 1)]) if inside else None
        in_view = bool(inside and surface is not None and np.isfinite(surface) and surface >= rng - DEPTH_TOL_M)
        sites.append({"key": row["anomaly_key"], "family_class": row["family_class"], "u_px": float(u), "v_px": float(v), "range_m": rng, "in_frame": bool(inside), "in_view": in_view})
        if inside:
            pts.append((u, v))
            keep.append(row)
            styles.append("-" if in_view else "--")
    figure, axis = plt.subplots(figsize=(k["width"] / DPI * 2.0, k["height"] / DPI * 1.35), dpi=DPI)
    figure.patch.set_facecolor(FACE)
    axis.imshow(image, interpolation="lanczos")
    margin = k["width"] * 0.42
    split = float(np.median([p[0] for p in pts])) if pts else k["width"] / 2
    anchors = place_labels(pts, 0.0, float(k["height"]), -margin * 0.1, k["width"] + margin * 0.1, split)
    annotate(axis, pts, keep, anchors, styles)
    axis.set_xlim(-margin, k["width"] + margin)
    axis.set_ylim(k["height"], 0)
    axis.axis("off")
    axis.set_title(f"{scene}: every damage site on the whole-observatory view, {preset} lighting, RTX path traced; display stretch and gamma {GAMMA:g} only", color=TEXT, fontsize=LABEL_FONT + 3)
    legend(axis)
    return save(figure, out / f"overview_{preset}.png", {"scene": scene, "preset": preset, "capture": side["buffers"]["rgb"]["path"], "eye_m": eye.tolist(),
                                                          "stretch_pct": STRETCH_PCT, "depth_tol_m": DEPTH_TOL_M, "sites": sites})


def plan(stage_path: Path, roots: list[str], rows: list[dict], basis: tuple, title: str, out_name: str, out: Path, outline_labels: dict[str, str]) -> dict:
    """Orthographic map of one component group from mesh points, every site of the group marked by arrow and label."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(stage_path))
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    origin, ex, ey = (np.asarray(b, float) for b in basis)
    clouds, centres = [], {}
    rng = np.random.default_rng(int(os.environ.get("DT_SEED", "50")))
    for root in roots:
        prim = stage.GetPrimAtPath(root)
        if not prim.IsValid():
            continue
        pts = []
        for p in Usd.PrimRange(prim):
            if p.IsA(UsdGeom.Mesh):
                points = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], dtype=float)
                if len(points):
                    m = np.asarray(cache.GetLocalToWorldTransform(p), dtype=float)
                    pts.append(np.c_[points, np.ones(len(points))] @ m)
        if pts:
            w = np.vstack(pts)[:, :3]
            clouds.append((root, w))
            centres[root] = w.mean(axis=0)
    total = sum(len(w) for _, w in clouds) or 1
    figure, axis = plt.subplots(figsize=(13, 9), dpi=DPI)
    figure.patch.set_facecolor(FACE)
    axis.set_facecolor(FACE)
    from scipy.spatial import ConvexHull  # outline of each named component

    for root, w in clouds:
        take = w[rng.choice(len(w), size=min(len(w), max(200, PLAN_POINTS * len(w) // total)), replace=False)]
        axis.scatter((take - origin) @ ex, (take - origin) @ ey, s=0.3, c="#5a5a5a", linewidths=0)
        if root in outline_labels:
            flat = np.c_[(w - origin) @ ex, (w - origin) @ ey]
            hull = ConvexHull(flat)
            ring = flat[np.r_[hull.vertices, hull.vertices[:1]]]
            axis.fill(ring[:, 0], ring[:, 1], color="#2a2a2a", zorder=0)
            axis.plot(ring[:, 0], ring[:, 1], color="#8a8a8a", lw=0.8)
            c = centres[root] - origin
            axis.text(c @ ex, c @ ey, outline_labels[root], color="#d0d0d0", fontsize=LABEL_FONT, ha="center", va="center", weight="bold")
    pts = [(float((np.asarray([r["x_m"], r["y_m"], r["z_m"]], float) - origin) @ ex), float((np.asarray([r["x_m"], r["y_m"], r["z_m"]], float) - origin) @ ey)) for r in rows]
    xs = [p[0] for p in pts] + [float(((w - origin) @ ex).min()) for _, w in clouds] + [float(((w - origin) @ ex).max()) for _, w in clouds]
    ys = [p[1] for p in pts] + [float(((w - origin) @ ey).min()) for _, w in clouds] + [float(((w - origin) @ ey).max()) for _, w in clouds]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    span = max(x1 - x0, y1 - y0)
    anchors = place_labels(pts, y1, y0, x0 - 0.3 * span, x1 + 0.3 * span, (x0 + x1) / 2)
    annotate(axis, pts, rows, anchors, ["-"] * len(rows))
    axis.set_xlim(x0 - 0.75 * span, x1 + 0.75 * span)
    axis.set_ylim(y0 - 0.05 * span, y1 + 0.05 * span)
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_title(title, color=TEXT, fontsize=LABEL_FONT + 3)
    legend(axis)
    return save(figure, out / out_name, {"stage": str(stage_path), "roots": roots, "basis": {"origin_m": origin.tolist(), "x": ex.tolist(), "y": ey.tolist()},
                                          "sites": [{"key": r["anomaly_key"], "family_class": r["family_class"], "location": r["location"], "plan_m": list(p)} for r, p in zip(rows, pts, strict=True)]})


def lwir_rows(table: Path) -> dict[tuple[str, str], dict]:
    """LWIR observability rows of the combined run keyed by anomaly and view."""
    with Path(table).open(encoding="utf-8") as handle:
        return {(r["key"], r["view"]): r for r in csv.DictReader(handle)}


def zoom(img: np.ndarray, u: float, v: float) -> tuple[np.ndarray, tuple[int, int]]:
    """A window of the frame around a projected site, clipped to the frame, with its top-left corner."""
    h, w = img.shape[:2]
    c0, r0 = max(int(u) - ZOOM_PX, 0), max(int(v) - ZOOM_PX, 0)
    return img[r0:min(int(v) + ZOOM_PX, h), c0:min(int(u) + ZOOM_PX, w)], (c0, r0)


def site_panel(renders: Path, lwir: Path, lwir_table: dict, scene_dir: Path, preset: str, row: dict, out: Path) -> dict:
    """One damage site in the inspector's survey and close-up views: healthy, damaged, their difference and a zoom around the site with its mask, then the LWIR frames where the run rendered them."""
    key = row["anomaly_key"]
    have_lwir = (lwir / f"lwir_{key}_survey.npz").is_file()
    rows_n = 2 + (2 if have_lwir else 0)
    figure, axes = plt.subplots(rows_n, 4, figsize=(19, 4.3 * rows_n), dpi=DPI, squeeze=False)
    figure.patch.set_facecolor(FACE)
    color = COLORS.get(row["family_class"], "#ffffff")
    shown = {}
    for r, view in enumerate(("survey", "closeup")):
        name = f"{key}_{view}"
        side = json.loads((renders / f"combined__{preset}__{name}.sidecar.json").read_text(encoding="utf-8"))
        h = (plt.imread(renders / f"healthy__{preset}__{name}__rgb.png")[..., :3] * 255).astype(np.uint8)
        d = (plt.imread(renders / f"combined__{preset}__{name}__rgb.png")[..., :3] * 255).astype(np.uint8)
        project, eye, k = camera(side)
        u, v, _ = project([row["x_m"], row["y_m"], row["z_m"]])
        rng = float(np.linalg.norm(np.asarray([row["x_m"], row["y_m"], row["z_m"]], float) - eye))
        mask_paths = sorted((scene_dir / "masks").glob(f"{key}__*__{preset}__{name}__damage_mask.npy"))
        mask = np.any([np.load(p) for p in mask_paths], axis=0) if mask_paths else None
        limits = stretch_limits(d)
        stretched = stretch(d, limits)
        panels = ((stretch(h, limits), "healthy"), (stretched, "damaged"), (difference(h, d), f"|damaged - healthy| x{DIFF_GAIN:g}"))
        for c, (img, label) in enumerate(panels):
            ax = axes[r][c]
            ax.imshow(img, interpolation="lanczos")
            if c == 2 and mask is not None and mask.any():
                ax.contour(mask, levels=[0.5], colors=[color], linewidths=0.8)
            ax.annotate("", (u, v), xytext=(u + k["width"] * 0.14, v - k["height"] * 0.14), arrowprops={"arrowstyle": "-|>", "color": "#ffd400", "lw": 1.8})
            ax.set_title(f"inspector {view} {rng:.1f} m, {label}", color=TEXT, fontsize=LABEL_FONT)
            ax.axis("off")
        crop, (c0, r0) = zoom(stretched, u, v)
        ax = axes[r][3]
        ax.imshow(crop, interpolation="nearest", extent=(c0 - 0.5, c0 + crop.shape[1] - 0.5, r0 + crop.shape[0] - 0.5, r0 - 0.5))
        if mask is not None and mask.any():
            ax.contour(np.arange(c0, c0 + crop.shape[1]), np.arange(r0, r0 + crop.shape[0]), mask[r0:r0 + crop.shape[0], c0:c0 + crop.shape[1]], levels=[0.5], colors=[color], linewidths=1.2)
        ax.scatter([u], [v], s=500, facecolors="none", edgecolors="#ffd400", linewidths=1.5)
        ax.set_title(f"zoom {2 * ZOOM_PX} px, mask outlined", color=TEXT, fontsize=LABEL_FONT)
        ax.axis("off")
        shown[view] = {"range_m": rng, "u_px": float(u), "v_px": float(v), "mask_files": [p.name for p in mask_paths], "mask_pixels": int(mask.sum()) if mask is not None else 0}
    if have_lwir:
        for r, view in enumerate(("survey", "closeup"), start=2):
            path = lwir / f"lwir_{key}_{view}.npz"
            if not path.is_file():
                for ax in axes[r]:
                    ax.axis("off")
                continue
            z = np.load(path)
            lr = lwir_table.get((key, view), {})
            delta = z["combined_clean"] - z["healthy_clean"]
            lim = max(float(np.nanpercentile(np.abs(delta), LWIR_SCALE_PCT)), float(lr.get("contrast_k") or 0), 1e-3)
            col, rw = json.loads(lr["projected_px"]) if lr.get("projected_px") else (None, None)
            status = f"{lr.get('status')}: contrast {float(lr.get('contrast_k') or 0):.3g} K against threshold {float(lr.get('threshold_k') or float('nan')):.3g} K"
            frames = ((z["healthy_noisy"], f"LWIR {view} healthy (K)", "inferno", None), (z["combined_noisy"], f"LWIR {view} damaged (K)", "inferno", None),
                      (delta, f"LWIR {view} change (K)", "coolwarm", lim))
            for c, (img, label, cmap, sym) in enumerate(frames):
                ax = axes[r][c]
                im = ax.imshow(img, cmap=cmap, vmin=-sym if sym else None, vmax=sym if sym else None)
                if col is not None:
                    ax.annotate("", (col, rw), xytext=(col + 80, rw - 70), arrowprops={"arrowstyle": "-|>", "color": "#ffd400", "lw": 1.8})
                ax.set_title(label, color=TEXT, fontsize=LABEL_FONT)
                ax.axis("off")
                cb = figure.colorbar(im, ax=ax, fraction=0.046)
                cb.ax.tick_params(colors=TEXT, labelsize=LABEL_FONT - 2)
            axes[r][0].text(0.0, -0.08, f"NETD noise in the healthy and damaged frames; the change is noise-free. Site {status}.", transform=axes[r][0].transAxes, color=TEXT, fontsize=LABEL_FONT, va="top")
            ax = axes[r][3]
            if col is not None:
                crop, (c0, r0) = zoom(delta, col, rw)
                zlim = max(float(np.nanmax(np.abs(crop))), 1e-3)
                im = ax.imshow(crop, cmap="coolwarm", vmin=-zlim, vmax=zlim, interpolation="nearest", extent=(c0 - 0.5, c0 + crop.shape[1] - 0.5, r0 + crop.shape[0] - 0.5, r0 - 0.5))
                ax.scatter([col], [rw], s=500, facecolors="none", edgecolors="#ffd400", linewidths=1.5)
                cb = figure.colorbar(im, ax=ax, fraction=0.046)
                cb.ax.tick_params(colors=TEXT, labelsize=LABEL_FONT - 2)
            ax.set_title(f"LWIR {view} change, zoom, local scale (K)", color=TEXT, fontsize=LABEL_FONT)
            ax.axis("off")
            shown[f"lwir_{view}"] = {k2: lr.get(k2) for k2 in ("range_m", "contrast_k", "threshold_k", "status", "observable", "projected_px")}
    obs = json.loads(row.get("observability") or "{}")
    inspector = "; ".join(f"{fp} {v['best_label']}" for fp, v in (obs.get("inspector") or {}).items()) or "no inspector capture"
    figure.suptitle(f"{caption(row).replace(chr(10), ', ')}. Inspector camera, best label per footprint: {inspector}. Display stretch and gamma {GAMMA:g}; arrows and outlines from truth.",
                    color=TEXT, fontsize=LABEL_FONT + 2)
    return save(figure, out / "sites" / f"site_{key}.png", {"key": key, "family_class": row["family_class"], "location": row["location"], "preset": preset,
                                                            "characteristic_size_m": row["characteristic_size_m"], "observability": obs, "views": shown,
                                                            "stretch_pct": STRETCH_PCT, "gamma": GAMMA, "diff_gain": DIFF_GAIN, "zoom_px": ZOOM_PX, "sites": [key]})


def gallery(renders: Path, scene_dir: Path, presets: dict[str, str], rows: list[dict], out: Path, scene: str) -> dict:
    """The first damage of each drawn family in its magnified diagnostic view: healthy, damaged and their difference on one shared stretch, cropped around its mask with the mask outlined."""
    picks = [sorted((r for r in rows if r["family_class"] == f), key=lambda r: r["anomaly_key"])[0] for f in COLORS if any(r["family_class"] == f for r in rows)]
    figure, axes = plt.subplots(len(picks), 3, figsize=(15, 5.4 * len(picks)), dpi=DPI, squeeze=False)
    figure.patch.set_facecolor(FACE)
    shown = []
    for i, row in enumerate(picks):
        key, preset, color = row["anomaly_key"], presets[row["anomaly_key"]], COLORS[row["family_class"]]
        name = f"{key}_diagnostic"
        side = json.loads((renders / f"combined__{preset}__{name}.sidecar.json").read_text(encoding="utf-8"))
        h = (plt.imread(renders / f"healthy__{preset}__{name}__rgb.png")[..., :3] * 255).astype(np.uint8)
        d = (plt.imread(renders / f"combined__{preset}__{name}__rgb.png")[..., :3] * 255).astype(np.uint8)
        project, eye, k = camera(side)
        u, v, _ = project([row["x_m"], row["y_m"], row["z_m"]])
        rng = float(np.linalg.norm(np.asarray([row["x_m"], row["y_m"], row["z_m"]], float) - eye))
        mask_paths = sorted((scene_dir / "masks").glob(f"{key}__*__{preset}__{name}__damage_mask.npy"))
        mask = np.any([np.load(p) for p in mask_paths], axis=0) if mask_paths else None
        masked = mask is not None and bool(mask.any())
        if masked:
            rr, cc = np.nonzero(mask)
            half = max(GALLERY_MIN_PX, int(GALLERY_MARGIN * max(np.ptp(rr), np.ptp(cc)) / 2) + 1)
            cu, cv = (cc.min() + cc.max()) / 2, (rr.min() + rr.max()) / 2
            r0, r1 = max(0, int(cv) - half), min(d.shape[0], int(cv) + half)
            c0, c1 = max(0, int(cu) - half), min(d.shape[1], int(cu) + half)
        else:
            r0, r1, c0, c1 = 0, d.shape[0], 0, d.shape[1]
        hc, dc = h[r0:r1, c0:c1], d[r0:r1, c0:c1]
        limits = stretch_limits(dc)
        extent = (c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5)
        for c, (img, label) in enumerate(((stretch(hc, limits), "healthy"), (stretch(dc, limits), "damaged, mask outlined"), (difference(hc, dc), f"|damaged - healthy| x{DIFF_GAIN:g}, mask outlined"))):
            ax = axes[i][c]
            ax.imshow(img, interpolation="nearest", extent=extent)
            if c > 0 and masked:
                ax.contour(np.arange(c0, c1), np.arange(r0, r1), mask[r0:r1, c0:c1], levels=[0.5], colors=[color], linewidths=1.2)
            if not masked:
                ax.scatter([u], [v], s=900, facecolors="none", edgecolors="#ffd400", linewidths=1.5)
            ax.set_title(label if masked else f"{label.split(',')[0]}, site ringed", color=TEXT, fontsize=LABEL_FONT)
            ax.axis("off")
        obs = json.loads(row.get("observability") or "{}")
        diagnostic = "; ".join(f"{fp} {v['best_label']}" for fp, v in (obs.get("diagnostic") or {}).items()) or "no diagnostic capture"
        inspector = "; ".join(f"{fp} {v['best_label']}" for fp, v in (obs.get("inspector") or {}).items()) or "no inspector capture"
        frame = f"crop {c1 - c0} by {r1 - r0} px" if masked else "whole frame, because the damage mask has no pixel in this view"
        axes[i][0].text(0.0, 1.10, f"{caption(row).replace(chr(10), ', ')}\ndiagnostic view at {rng:.2f} m, {preset} lighting, {frame}. Diagnostic: {diagnostic}. Inspector: {inspector}",
                        transform=axes[i][0].transAxes, color=color, fontsize=LABEL_FONT, va="bottom")
        shown.append({"key": key, "family_class": row["family_class"], "location": row["location"], "preset": preset, "range_m": rng, "crop_px": [int(c0), int(r0), int(c1), int(r1)],
                      "mask_files": [p.name for p in mask_paths], "mask_pixels": int(mask.sum()) if mask is not None else 0, "stretch_limits": limits, "observability": obs})
    figure.suptitle(f"{scene}: one damage of each drawn family in its magnified diagnostic view (not the inspector camera); healthy and damaged share one display stretch, gamma {GAMMA:g}",
                    color=TEXT, fontsize=LABEL_FONT + 2)
    figure.subplots_adjust(hspace=0.45, top=0.93)
    return save(figure, out / "damage_gallery.png", {"scene": scene, "views": shown, "stretch_pct": STRETCH_PCT, "gamma": GAMMA, "diff_gain": DIFF_GAIN,
                                                     "margin": GALLERY_MARGIN, "min_px": GALLERY_MIN_PX, "sites": [s["key"] for s in shown]})


def difference_audit(renders: Path, scene_dir: Path, presets: dict[str, str], rows: list[dict], scene: str) -> list[dict]:
    """Per damage and view, how many pixels of the healthy-to-damaged RGB and normals differences change inside and outside the dilated damage mask: changes outside with unchanged normals are sampling noise, changed normals outside are geometry."""
    lib = xp or np
    if xp is not None:
        from cupyx.scipy import ndimage
    else:  # pragma: no cover - a login shell without CUDA
        from scipy import ndimage
    out = []
    for row in rows:
        key, preset = row["anomaly_key"], presets[row["anomaly_key"]]
        for view in AUDIT_VIEWS:
            name = f"{key}_{view}"
            mask_paths = sorted((scene_dir / "masks").glob(f"{key}__*__{preset}__{name}__damage_mask.npy"))
            record = {"scene": scene, "anomaly_key": key, "family_class": row["family_class"], "preset": preset, "view": view, "mask_files": len(mask_paths)}
            for channel, suffix, level in (("rgb", "rgb", AUDIT_RGB_LEVEL), ("normals", "normals", AUDIT_NORMAL_LEVEL)):
                h = lib.asarray(plt.imread(renders / f"healthy__{preset}__{name}__{suffix}.png")[..., :3], dtype=lib.float32)
                d = lib.asarray(plt.imread(renders / f"combined__{preset}__{name}__{suffix}.png")[..., :3], dtype=lib.float32)
                changed = lib.abs(d - h).max(axis=-1) > level / 255.0
                mask = lib.zeros(changed.shape, dtype=bool)
                for p in mask_paths:
                    mask |= lib.asarray(np.load(p)).astype(bool)
                near = ndimage.binary_dilation(mask, iterations=AUDIT_DILATE_PX, brute_force=True) if bool(mask.any()) else mask
                record |= {f"{channel}_changed_px": int(changed.sum()), f"{channel}_changed_outside_px": int((changed & ~near).sum())}
            record |= {"mask_px": int(mask.sum()), "frame_px": int(mask.size), "rgb_level": AUDIT_RGB_LEVEL, "normal_level": AUDIT_NORMAL_LEVEL, "dilate_px": AUDIT_DILATE_PX}
            out.append(record)
    print(f"[atlas audit] {scene}: {len(out)} damage views, rgb changed outside the mask in {sum(r['rgb_changed_outside_px'] > 0 for r in out)}, normals in {sum(r['normals_changed_outside_px'] > 0 for r in out)}", flush=True)
    return out


def lwir_overview(lwir: Path, lwir_table: dict, rows: list[dict], out: Path, scene: str) -> dict:
    """LWIR windows around every perforation and tear site at the close-up clearance: the damaged apparent temperature and its noise-free change on local scales, each with its contrast, threshold and status."""
    keyed = [r for r in rows if r["family_class"] in ("film_perforation", "membrane_or_panel_tear") and (lwir / f"lwir_{r['anomaly_key']}_closeup.npz").is_file()]
    skipped = sorted({r["family_class"] for r in rows} - {r["family_class"] for r in keyed})
    cols = 4
    nrows = (len(keyed) + 1) // 2
    figure, axes = plt.subplots(nrows, cols, figsize=(4.6 * cols, 4.0 * nrows), dpi=DPI, squeeze=False)
    figure.patch.set_facecolor(FACE)
    sites = []
    for i, row in enumerate(keyed):
        z = np.load(lwir / f"lwir_{row['anomaly_key']}_closeup.npz")
        lr = lwir_table.get((row["anomaly_key"], "closeup"), {})
        col, rw = json.loads(lr["projected_px"]) if lr.get("projected_px") else (z["combined_clean"].shape[1] // 2, z["combined_clean"].shape[0] // 2)
        c0, r0 = max(int(col) - LWIR_ZOOM_PX, 0), max(int(rw) - LWIR_ZOOM_PX, 0)
        win = (slice(r0, int(rw) + LWIR_ZOOM_PX), slice(c0, int(col) + LWIR_ZOOM_PX))
        damaged, delta = z["combined_noisy"][win], (z["combined_clean"] - z["healthy_clean"])[win]
        zlim = max(float(np.nanmax(np.abs(delta))), 1e-3)
        a_t, a_d = axes[i // 2][2 * (i % 2)], axes[i // 2][2 * (i % 2) + 1]
        extent = (c0 - 0.5, c0 + damaged.shape[1] - 0.5, r0 + damaged.shape[0] - 0.5, r0 - 0.5)
        im = a_t.imshow(damaged, cmap="inferno", interpolation="nearest", extent=extent)
        figure.colorbar(im, ax=a_t, fraction=0.046).ax.tick_params(colors=TEXT, labelsize=LABEL_FONT - 3)
        im = a_d.imshow(delta, cmap="coolwarm", vmin=-zlim, vmax=zlim, interpolation="nearest", extent=extent)
        figure.colorbar(im, ax=a_d, fraction=0.046).ax.tick_params(colors=TEXT, labelsize=LABEL_FONT - 3)
        for ax in (a_t, a_d):
            ax.scatter([col], [rw], s=420, facecolors="none", edgecolors="#ffd400", linewidths=1.4)
            ax.axis("off")
        a_t.set_title(f"{row['anomaly_key']} {SHORT.get(row['family_class'], row['family_class'])}, 5 m: damaged (K)", color=TEXT, fontsize=LABEL_FONT - 1)
        a_d.set_title(f"change {float(lr.get('contrast_k') or 0):.3g} K vs {float(lr.get('threshold_k') or float('nan')):.3g} K, {lr.get('status')}", color=TEXT, fontsize=LABEL_FONT - 1)
        sites.append({"key": row["anomaly_key"], "view": "closeup", "range_m": lr.get("range_m"), "contrast_k": lr.get("contrast_k"), "threshold_k": lr.get("threshold_k"),
                      "status": lr.get("status"), "observable": lr.get("observable"), "window_px": [c0, r0, damaged.shape[1], damaged.shape[0]]})
    for ax in axes.ravel()[2 * len(keyed):]:
        ax.axis("off")
    figure.suptitle(f"{scene}: LWIR at the close-up clearance around every perforation and tear site, local colour scales. Measured: the window carries CP3 temperatures; "
                    f"unsourced: more than half of it does not, so the change is not a measurement. Not shown, unsourced throughout this version: {', '.join(skipped) or 'none'}.",
                    color=TEXT, fontsize=LABEL_FONT + 1, wrap=True)
    return save(figure, out / "lwir_overview.png", {"scene": scene, "lwir_zoom_px": LWIR_ZOOM_PX, "not_shown_families": skipped, "sites": sites})



LWIR_LINTHRESH_K = float(os.environ.get("DT_ATLAS_LWIR_LINTHRESH_K", "0.05"))  # linear band of the symmetric-log change scale, about the camera's lens NETD
LWIR_UNKNOWN_SHOW = float(os.environ.get("DT_ATLAS_LWIR_UNKNOWN_SHOW", "0.5"))  # unknown fraction above which a pixel is drawn as having no CP3 temperature
LWIR_HIT_SHOW = float(os.environ.get("DT_ATLAS_LWIR_HIT_SHOW", "0.5"))  # fraction of a pixel's rays that must hit the observatory for it to be drawn as surface, not space
LWIR_TEMP_PCT = tuple(float(v) for v in os.environ.get("DT_ATLAS_LWIR_TEMP_PCT", "1,99.5").split(","))  # percentiles of the sourced healthy pixels that set the temperature scale
LWIR_ZOOM_PAD_PX = int(os.environ.get("DT_ATLAS_LWIR_WHOLE_ZOOM_PAD_PX", "90"))  # margin around the sunshield sites in the zoom row, in frame pixels
LABEL_MARGIN = float(os.environ.get("DT_ATLAS_LABEL_MARGIN", "0.75"))  # label column right of a change panel, as a fraction of the frame width
SHIELD_FAMILIES = ("film_perforation", "membrane_or_panel_tear")
UNSOURCED_RGBA = (0.42, 0.42, 0.42, 1.0)
SPACE_RGBA = (0.07, 0.07, 0.07, 1.0)
RULE_TITLES = {"cell": "cell rule (damage micro-triangles at their own CP3 cell; a window unsourced when any pixel lacks a temperature)",
               "leaf": "leaf rule (micro-triangles at their replaced host's CP3 temperature; unsourced when most pixels lack one)"}


def rule_title(rule: str, rule_of_record: str) -> str:
    """A rule's description, marked when it is the rule the run of record used."""
    return f"{RULE_TITLES[rule]}, {'the run of record' if rule == rule_of_record else 're-rendered, in no run of record'}"
VERDICT_COLORS = {"observable": "#76b900", "below": "#c08a00", "unsourced": "#5a5a5a", "absent": "#262626", "capped": "#8e5ad6"}


def cold_hot():
    """Diverging map with a dark centre, so an unchanged surface reads dark and a change reads blue or red."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("cold_hot", ["#6fb6ff", "#1f5fd6", "#1c1c1c", "#d63a1f", "#ffb36f"])


def verdict_word(v: dict) -> str:
    """One word or phrase for a channel verdict."""
    if not v.get("in_frame", True) or v.get("status") in ("out_of_frame", "occluded"):
        return {"occluded": "occluded"}.get(v.get("status"), "out of frame")
    if v.get("observable") or v.get("status") == "visible":
        return "observable"
    if v.get("status") == "measured":
        return "no change seen" if float(v.get("contrast_k") or 0.0) == 0.0 else "below threshold"
    return {"unsourced": "unsourced", "sampling_capped": "sampling capped"}.get(v.get("status"), str(v.get("status")).replace("_", " "))


def verdict_text(row: dict, v: dict) -> str:
    """Short site label with the LWIR change against its threshold and the verdict."""
    head = f"{row['anomaly_key']} {SHORT.get(row['family_class'], row['family_class'])}"
    if not v.get("in_frame", True):
        return f"{head}: out of frame"
    threshold = v.get("threshold_k")
    t_text = f"{threshold:.3g} K" if threshold is not None and np.isfinite(threshold) else "no noise sample"
    return f"{head}: {v['contrast_k']:.3g} K vs {t_text}, {verdict_word(v)}"


def thermal_image(apparent, unknown, limits: tuple[float, float], space=None) -> np.ndarray:
    """Apparent temperature in the inferno map, pixels without a CP3 temperature in flat grey, empty space dark."""
    lo, hi = limits
    rgba = plt.get_cmap("inferno")(np.clip((np.asarray(apparent) - lo) / max(hi - lo, 1e-6), 0, 1))
    rgba[np.asarray(unknown) > LWIR_UNKNOWN_SHOW] = UNSOURCED_RGBA
    if space is not None:
        rgba[space] = SPACE_RGBA
    return rgba


def change_image(delta, unknown, zlim: float, space=None):
    """Signed temperature change on a symmetric-log scale with a dark centre, unsourced pixels in flat grey, empty space dark, with the norm for its colour bar."""
    from matplotlib.colors import SymLogNorm
    norm = SymLogNorm(linthresh=LWIR_LINTHRESH_K, vmin=-zlim, vmax=zlim, base=10)
    rgba = cold_hot()(norm(np.nan_to_num(np.asarray(delta))))
    rgba[np.asarray(unknown) > LWIR_UNKNOWN_SHOW] = UNSOURCED_RGBA
    if space is not None:
        rgba[space] = SPACE_RGBA
    return rgba, norm


def right_labels(axis, points, rows, texts, styles, width: float, height: float):
    """Rings on the sites and arrows to labels stacked in the column right of the frame."""
    anchors = place_labels(points, 0.0, height, 0.0, width * 1.02, -1e12)
    annotate(axis, points, rows, anchors, styles, texts)
    axis.set_xlim(-0.5, width * (1 + LABEL_MARGIN))
    axis.set_ylim(height - 0.5, -0.5)


def panel_axis(axis, title: str):
    axis.set_facecolor(FACE)
    axis.axis("off")
    axis.set_title(title, color=TEXT, fontsize=LABEL_FONT + 1, loc="left", wrap=True)


def colour_bar(figure, axis, mappable, label: str, horizontal: bool = False):
    bar = figure.colorbar(mappable, ax=axis, fraction=0.035 if not horizontal else 0.05, pad=0.01 if not horizontal else 0.02, orientation="horizontal" if horizontal else "vertical",
                          shrink=1.0 if not horizontal else 0.55, anchor=(0.0, 1.0) if horizontal else (0.0, 0.5))
    bar.ax.tick_params(colors=TEXT, labelsize=LABEL_FONT - 2)
    bar.set_label(label, color=TEXT, fontsize=LABEL_FONT - 1)


def zoom_box(points: list[tuple[float, float]], width: int, height: int) -> tuple[slice, slice]:
    """Rows and columns of a frame-aspect box around the given sites with the zoom margin."""
    us, vs = [p[0] for p in points], [p[1] for p in points]
    u0, u1, v0, v1 = min(us) - LWIR_ZOOM_PAD_PX, max(us) + LWIR_ZOOM_PAD_PX, min(vs) - LWIR_ZOOM_PAD_PX, max(vs) + LWIR_ZOOM_PAD_PX
    aspect = width / height
    if (u1 - u0) / (v1 - v0) < aspect:
        grow = ((v1 - v0) * aspect - (u1 - u0)) / 2
        u0, u1 = u0 - grow, u1 + grow
    else:
        grow = ((u1 - u0) / aspect - (v1 - v0)) / 2
        v0, v1 = v0 - grow, v1 + grow
    u0, v0 = max(0, int(u0)), max(0, int(v0))
    return slice(v0, min(height, int(v1) + 1)), slice(u0, min(width, int(u1) + 1))


def zoom_panel(axis, image, box, points, rows, title):
    """A crop of a full-frame image with every listed site ringed and keyed beside its ring."""
    rs, cs = box
    axis.imshow(image[rs, cs], interpolation="nearest", extent=(cs.start - 0.5, cs.stop - 0.5, rs.stop - 0.5, rs.start - 0.5))
    for i, ((u, v), row) in enumerate(zip(points, rows, strict=True)):
        color = COLORS.get(row["family_class"], "#ffffff")
        axis.scatter([u], [v], s=200, facecolors="none", edgecolors=color, linewidths=1.6)
        dy = (-1) ** i * (0.035 + 0.02 * (i % 3)) * (rs.stop - rs.start)
        axis.annotate(row["anomaly_key"], (u, v), xytext=(u + 0.03 * (cs.stop - cs.start), v + dy), color=color, fontsize=LABEL_FONT - 1, weight="bold",
                      arrowprops={"arrowstyle": "-", "color": color, "lw": 0.8})
    panel_axis(axis, title)


def lwir_whole(scenes: dict, renders: Path, preset: str, rows: list[dict], out: Path, scene: str, rule_of_record: str) -> tuple[list[dict], list[dict]]:
    """The whole telescope from one overview capture's pose, healthy against damaged, visible beside LWIR under both LWIR rules with a zoom on the sunshield damage, and the inspector LWIR camera's own whole-telescope frame on the same line of sight, every site marked with its verdict."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    side = json.loads((renders / f"combined__{preset}__calibration.sidecar.json").read_text(encoding="utf-8"))
    project, eye, k = camera(side)
    width, height = int(k["width"]), int(k["height"])
    depth = np.load(renders / side["buffers"]["distance_to_camera"]["path"])
    rgb = {s: plt.imread(renders / f"{s}__{preset}__calibration__rgb.png") for s in ("healthy", "combined")}
    rgb = {s: (a * 255).astype(np.uint8) if a.dtype != np.uint8 else a for s, a in rgb.items()}
    limits = stretch_limits(rgb["combined"])
    shield = [r for r in rows if r["family_class"] in SHIELD_FAMILIES]
    first = next(iter(scenes.values()))
    maps = {"healthy": first.radiometric_map("healthy", side, [r["anomaly_key"] for r in shield])}
    whole, verdict_rows = {}, []
    for rule, sc in scenes.items():
        maps[rule] = sc.radiometric_map("combined", side, [r["anomaly_key"] for r in shield])
        whole[rule] = sc.whole_telescope(side, [r["anomaly_key"] for r in rows])
        for row, v in zip(rows, whole[rule]["verdicts"], strict=True):
            verdict_rows.append({"scene": scene, "anomaly_key": row["anomaly_key"], "family_class": row["family_class"], "channel": "lwir", "view": f"whole_telescope_{preset}", "rule": rule,
                                 "range_m": float(np.linalg.norm(np.asarray(sc.records[row["anomaly_key"]]["centroid_world_m"]) - whole[rule]["pose"]["position"])),
                                 **{c: v.get(c) for c in ("in_frame", "contrast_k", "signed_contrast_k", "threshold_k", "measured_noise_k", "window_unknown_mean", "window_unknown_max", "status", "observable",
                                                          "samples_per_side", "samples_required", "footprint_px")}})
    arrays = {"healthy_apparent_k": maps["healthy"]["apparent_k"], "healthy_unknown": maps["healthy"]["unknown"], "healthy_hit": maps["healthy"]["hit"]}
    for rule in scenes:
        arrays |= {f"combined_{rule}_apparent_k": maps[rule]["apparent_k"], f"combined_{rule}_unknown": maps[rule]["unknown"]}
        for state in ("healthy", "combined"):
            for kind in ("clean", "noisy"):
                arrays[f"inspector_{rule}_{state}_{kind}_k"] = np.asarray(whole[rule]["frames"][state][kind]["apparent_k"])
    (out / "lwir_whole").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "lwir_whole" / f"lwir_whole_{preset}.npz", **{n: np.asarray(a, dtype=np.float32) for n, a in arrays.items()})
    space = maps["healthy"]["hit"] < LWIR_HIT_SHOW
    sourced = (maps["healthy"]["unknown"] <= LWIR_UNKNOWN_SHOW) & ~space
    t_lim = tuple(float(v) for v in np.percentile(maps["healthy"]["apparent_k"][sourced], list(LWIR_TEMP_PCT))) if sourced.any() else (0.0, 1.0)
    deltas = {rule: maps[rule]["apparent_k"] - maps["healthy"]["apparent_k"] for rule in scenes}
    zlim = max([float(np.max(np.abs(d[(maps[r]["unknown"] <= LWIR_UNKNOWN_SHOW) & sourced]))) if ((maps[r]["unknown"] <= LWIR_UNKNOWN_SHOW) & sourced).any() else 0.0 for r, d in deltas.items()] + [10 * LWIR_LINTHRESH_K])

    pts_all, sites = [], []
    for row in rows:
        u, v, z = project([row["x_m"], row["y_m"], row["z_m"]])
        rng = float(np.linalg.norm(np.asarray([row["x_m"], row["y_m"], row["z_m"]], float) - eye))
        inside = z > 0 and 0 <= u < width and 0 <= v < height
        surface = float(depth[min(int(v), height - 1), min(int(u), width - 1)]) if inside else None
        in_view = bool(inside and surface is not None and np.isfinite(surface) and surface >= rng - DEPTH_TOL_M)
        pts_all.append((u, v, inside, "-" if in_view else "--"))
        sites.append({"key": row["anomaly_key"], "family_class": row["family_class"], "u_px": float(u), "v_px": float(v), "range_m": rng, "in_frame": bool(inside), "in_view_rgb": in_view})
    shield_idx = [i for i, r in enumerate(rows) if r["family_class"] in SHIELD_FAMILIES]
    verdict_of = {rule: dict(zip([r["anomaly_key"] for r in rows], w["verdicts"], strict=True)) for rule, w in whole.items()}
    visible_change = difference(rgb["healthy"], rgb["combined"])
    change_rgba = {}

    ratios = [1, 1, 1 + LABEL_MARGIN]
    figure, axes = plt.subplots(4, 3, figsize=(7.2 * sum(ratios), 6.9 * 4), dpi=DPI, gridspec_kw={"width_ratios": ratios})
    figure.patch.set_facecolor(FACE)
    axes[0][0].imshow(stretch(rgb["healthy"], limits), interpolation="lanczos")
    axes[0][1].imshow(stretch(rgb["combined"], limits), interpolation="lanczos")
    axes[0][2].imshow(visible_change, interpolation="lanczos")
    panel_axis(axes[0][0], f"Visible, healthy ({preset} lighting, RTX path traced)")
    panel_axis(axes[0][1], "Visible, damaged, same exposure and stretch")
    panel_axis(axes[0][2], f"Visible change |damaged - healthy| x{DIFF_GAIN:g}")
    keep = [i for i in range(len(rows)) if pts_all[i][2]]
    right_labels(axes[0][2], [pts_all[i][:2] for i in keep], [rows[i] for i in keep], [f"{rows[i]['anomaly_key']} {SHORT.get(rows[i]['family_class'], rows[i]['family_class'])}" for i in keep],
                 [pts_all[i][3] for i in keep], width, height)
    for r_i, rule in enumerate(scenes, start=1):
        a_h, a_d, a_c = axes[r_i]
        a_h.imshow(thermal_image(maps["healthy"]["apparent_k"], maps["healthy"]["unknown"], t_lim, space), interpolation="lanczos")
        a_d.imshow(thermal_image(maps[rule]["apparent_k"], maps[rule]["unknown"], t_lim, space), interpolation="lanczos")
        change_rgba[rule], norm = change_image(deltas[rule], np.maximum(maps[rule]["unknown"], maps["healthy"]["unknown"]), zlim, space)
        a_c.imshow(change_rgba[rule], interpolation="nearest")
        panel_axis(a_h, "LWIR 8-14 um radiometric map, healthy (no lens, no noise)" if r_i == 1 else "LWIR healthy, identical under both rules")
        panel_axis(a_d, f"LWIR damaged, {rule} rule")
        panel_axis(a_c, f"LWIR change, {rule_title(rule, rule_of_record)}")
        colour_bar(figure, a_h, ScalarMappable(Normalize(*t_lim), cmap="inferno"), "apparent temperature (K)")
        colour_bar(figure, a_c, ScalarMappable(norm, cmap=cold_hot()), "change (K), symmetric log", horizontal=True)
        keep = [i for i in shield_idx if pts_all[i][2]]
        right_labels(a_c, [pts_all[i][:2] for i in keep], [rows[i] for i in keep], [verdict_text(rows[i], verdict_of[rule][rows[i]["anomaly_key"]]) for i in keep], [pts_all[i][3] for i in keep], width, height)
    in_shield = [i for i in shield_idx if pts_all[i][2]]
    zoom = zoom_box([pts_all[i][:2] for i in in_shield], width, height) if in_shield else None
    for c_i, (image, title) in enumerate([(visible_change, f"Zoom: visible change x{DIFF_GAIN:g}")] + [(change_rgba[r], f"Zoom: LWIR change, {r} rule") for r in scenes]):
        if zoom is None:
            panel_axis(axes[3][c_i], "no sunshield site in this frame")
            continue
        zoom_panel(axes[3][c_i], image, zoom, [pts_all[i][:2] for i in in_shield], [rows[i] for i in in_shield], title)
    pose = next(iter(whole.values()))["pose"]
    sourced_bodies = "only the sunshield carries a CP3 temperature" if not first.boundaries else \
        "the sunshield carries CP3 temperatures and " + " and ".join(f"{name.replace('_', ' ')} {b['temperature_k']:g} K at emittance {b['emittance']:g}" for name, b in first.boundaries.items()) + " from the CP3 bracket"
    figure.suptitle(f"{scene}: the whole observatory from the {preset} overview pose, {pose['rgb_range_m']:.1f} m from its look-at point, healthy against damaged. Grey: no sourced temperature ({sourced_bodies}). "
                    f"Labels give each sunshield site's verdict in the inspector LWIR camera's own frame on this line of sight at {pose['range_m']:.1f} m (next figure); dashed rings: sites the visible capture sees behind geometry.",
                    color=TEXT, fontsize=LABEL_FONT + 2, wrap=True)
    figure.subplots_adjust(wspace=0.04, hspace=0.16, top=0.95)
    fig_maps = save(figure, out / f"lwir_whole_{preset}.png", {"scene": scene, "preset": preset, "capture": side["buffers"]["rgb"]["path"], "eye_m": eye.tolist(), "rules": {r: rule_title(r, rule_of_record) for r in scenes},
                                                              "rule_of_record": rule_of_record, "boundaries": first.boundaries,
                                                              "map_supersample": maps["healthy"]["supersample"], "temperature_limits_k": t_lim, "change_limit_k": zlim, "linthresh_k": LWIR_LINTHRESH_K,
                                                              "unknown_show": LWIR_UNKNOWN_SHOW, "hit_show": LWIR_HIT_SHOW, "zoom_box_px": [zoom[1].start, zoom[0].start, zoom[1].stop, zoom[0].stop] if zoom else None,
                                                              "arrays": f"lwir_whole/lwir_whole_{preset}.npz", "site_blocks": maps["healthy"]["blocks"], "sites": sites, "inspector_verdicts": list(verdict_rows)})

    cfg = first.cfg
    figure, axes = plt.subplots(len(scenes), 3, figsize=(6.4 * sum(ratios), 6.2 * len(scenes)), dpi=DPI, gridspec_kw={"width_ratios": ratios}, squeeze=False)
    figure.patch.set_facecolor(FACE)
    for r_i, (rule, w) in enumerate(whole.items()):
        fh, fc = w["frames"]["healthy"], w["frames"]["combined"]
        unk_h, unk_c = np.asarray(fh["clean"]["unknown_fraction"]), np.asarray(fc["clean"]["unknown_fraction"])
        sky = np.asarray(fh["first_face"]) < 0
        src = (unk_h <= LWIR_UNKNOWN_SHOW) & ~sky
        lim = tuple(float(v) for v in np.percentile(np.asarray(fh["clean"]["apparent_k"])[src], list(LWIR_TEMP_PCT))) if src.any() else (0.0, 1.0)
        a_h, a_d, a_c = axes[r_i]
        a_h.imshow(thermal_image(fh["noisy"]["apparent_k"], unk_h, lim, sky), interpolation="nearest")
        a_d.imshow(thermal_image(fc["noisy"]["apparent_k"], unk_c, lim, sky), interpolation="nearest")
        delta = np.asarray(fc["clean"]["apparent_k"]) - np.asarray(fh["clean"]["apparent_k"])
        rgba, norm = change_image(delta, np.maximum(unk_h, unk_c), zlim, sky)
        a_c.imshow(rgba, interpolation="nearest")
        panel_axis(a_h, f"Inspector LWIR, healthy, with noise ({cfg.width}x{cfg.height} at {w['pose']['range_m']:.1f} m)")
        panel_axis(a_d, f"Inspector LWIR, damaged, with noise, {rule} rule")
        panel_axis(a_c, f"Noise-free change, {rule} rule; detection needs {first_detect_sigma()} x the measured noise")
        colour_bar(figure, a_h, ScalarMappable(Normalize(*lim), cmap="inferno"), "apparent temperature (K)")
        colour_bar(figure, a_c, ScalarMappable(norm, cmap=cold_hot()), "change (K), symmetric log", horizontal=True)
        vs = [verdict_of[rule][rows[i]["anomaly_key"]] for i in shield_idx]
        keep = [j for j, v in enumerate(vs) if v.get("in_frame")]
        right_labels(a_c, [tuple(vs[j]["projected_px"]) for j in keep], [rows[shield_idx[j]] for j in keep], [verdict_text(rows[shield_idx[j]], vs[j]) for j in keep], ["-"] * len(keep), cfg.width, cfg.height)
    figure.suptitle(f"{scene}: what the inspector's LWIR camera sees of the whole observatory on the {preset} line of sight, backed off until its field covers the overview; "
                    f"each site supersampled and judged by the combined run's contrast-against-measured-noise rule. Grey: no sourced temperature ({sourced_bodies}).", color=TEXT, fontsize=LABEL_FONT + 2, wrap=True)
    figure.subplots_adjust(wspace=0.04, hspace=0.2, top=0.88)
    fig_sensor = save(figure, out / f"lwir_inspector_whole_{preset}.png", {"scene": scene, "preset": preset, "pose": {k2: (v.tolist() if hasattr(v, "tolist") else v) for k2, v in pose.items()},
                                                                          "camera": {"width": cfg.width, "height": cfg.height, "focal_length_m": cfg.focal_length_m, "pixel_pitch_m": cfg.pixel_pitch_m},
                                                                          "rules": {r: rule_title(r, rule_of_record) for r in scenes}, "rule_of_record": rule_of_record, "arrays": f"lwir_whole/lwir_whole_{preset}.npz",
                                                                          "sites": [{"rule": rule, **{k2: v.get(k2) for k2 in ("key", "in_frame", "projected_px", "contrast_k", "threshold_k", "status", "observable")}}
                                                                                    for rule, w in whole.items() for v in w["verdicts"]]})
    return [fig_maps, fig_sensor], verdict_rows


def first_detect_sigma() -> str:
    """The detection multiple the LWIR verdicts apply, as text."""
    from dtlib import lwir_scene
    return f"{lwir_scene.DETECT_SIGMA:g}"


def matrix_group(cell: dict) -> str:
    """Colour group of one detection-matrix cell."""
    word = verdict_word(cell)
    return {"observable": "observable", "unsourced": "unsourced", "sampling capped": "capped", "out of frame": "absent", "occluded": "absent", "absent": "absent"}.get(word, "below")


def detection_matrix(observability_rgb: Path, observability_lwir: Path, port_rows: list[dict], whole_rows: list[dict], rows: list[dict], out: Path, scene: str, rule_of_record: str) -> tuple[dict, list[dict]]:
    """Every drawn damage against every channel, range and LWIR rule: which camera at which distance shows it, read from the run of record's tables, the re-rendered windows and the whole-telescope frames."""
    rgb, lw = pd_read(observability_rgb), pd_read(observability_lwir)
    order = ("visible", "below_resolution", "unresolved", "occluded", "out_of_frame")
    cells = []
    for row in rows:
        key = row["anomaly_key"]
        for view, label in (("survey", "RGB survey"), ("closeup", "RGB close-up"), ("diagnostic", "RGB diagnostic (magnified)")):
            sub = [r for r in rgb if r["key"] == key and r["view"] == view]
            obs = any(str(r["observable"]) == "True" for r in sub)
            status = "visible" if obs else (min((r["status"] for r in sub), key=lambda s: order.index(s) if s in order else len(order)) if sub else "absent")
            cells.append({"anomaly_key": key, "family_class": row["family_class"], "column": label, "channel": "rgb", "view": view, "rule": "", "range_m": float(sub[0]["range_m"]) if sub else None,
                          "status": status, "observable": obs, "in_frame": status not in ("out_of_frame", "absent"), "contrast_k": None, "threshold_k": None})
        rerendered = [rule for rule in RULE_TITLES if rule != rule_of_record]
        for rule, source in ((rule_of_record, [r for r in lw if r["key"] == key]), *[(rule, [r for r in port_rows if r["key"] == key and r["rule"] == rule]) for rule in rerendered]):
            for view, label in (("survey", "LWIR survey"), ("closeup", "LWIR close-up")):
                v = next((r for r in source if r["view"] == view), None)
                if v is None:
                    continue
                threshold = v.get("threshold_k")
                cells.append({"anomaly_key": key, "family_class": row["family_class"], "column": f"{label}, {rule} rule", "channel": "lwir", "view": view, "rule": rule,
                              "range_m": float(v["range_m"]) if v.get("range_m") not in (None, "") else None, "status": v["status"], "observable": str(v["observable"]) == "True", "in_frame": True,
                              "contrast_k": float(v["contrast_k"]), "threshold_k": float(threshold) if threshold not in (None, "") else None})
        for w in (w for w in whole_rows if w["anomaly_key"] == key):
            cells.append({"anomaly_key": key, "family_class": row["family_class"], "column": f"LWIR {w['view'].replace('whole_telescope_', 'whole telescope, ')}, {w['rule']} rule", "channel": "lwir",
                          "view": w["view"], "rule": w["rule"], "range_m": w["range_m"], "status": w["status"], "observable": bool(w.get("observable")), "in_frame": bool(w.get("in_frame")),
                          "contrast_k": w.get("contrast_k"), "threshold_k": w.get("threshold_k")})
    columns = list(dict.fromkeys(c["column"] for c in cells))
    keys = [r["anomaly_key"] for r in rows]
    figure, axis = plt.subplots(figsize=(1.55 * len(columns) + 4, 0.5 * len(keys) + 3), dpi=DPI)
    figure.patch.set_facecolor(FACE)
    axis.set_facecolor(FACE)
    for c in cells:
        x, y = columns.index(c["column"]), keys.index(c["anomaly_key"])
        axis.add_patch(plt.Rectangle((x - 0.47, y - 0.42), 0.94, 0.84, color=VERDICT_COLORS[matrix_group(c)]))
        text = verdict_word(c)
        if c["contrast_k"] is not None and c["in_frame"]:
            text += f"\n{c['contrast_k']:.2g} K" + (f" / {c['threshold_k']:.2g}" if c["threshold_k"] is not None and np.isfinite(c["threshold_k"]) else "")
        axis.text(x, y, text, ha="center", va="center", color=TEXT, fontsize=LABEL_FONT - 4)
    axis.set_xlim(-0.6, len(columns) - 0.4)
    axis.set_ylim(len(keys) - 0.5, -0.5)
    axis.set_xticks(range(len(columns)), [c.replace(", ", "\n") for c in columns], color=TEXT, fontsize=LABEL_FONT - 3)
    axis.set_yticks(range(len(keys)), [f"{r['anomaly_key']} {SHORT.get(r['family_class'], r['family_class'])} {float(r['characteristic_size_m']) * 1e3:.3g} mm" for r in rows], color=TEXT, fontsize=LABEL_FONT - 2)
    axis.xaxis.tick_top()
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.tick_params(length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=VERDICT_COLORS[g], label=lab) for g, lab in (("observable", "observable: beyond the detection rule"), ("below", "present but below resolution, contrast or threshold, or no change seen"),
                                                                                              ("unsourced", "unsourced: no CP3 temperature in the window"), ("capped", "sampling capped"), ("absent", "out of frame or occluded"))]
    axis.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False, labelcolor=TEXT, fontsize=LABEL_FONT - 2)
    figure.suptitle(f"{scene}: which channel shows each damage at which range. RGB and the LWIR {rule_of_record} rule from the run of record (reproduced exactly); "
                    f"the LWIR {' and '.join(rerendered)} rule re-rendered, in no run of record; whole-telescope cells from the inspector LWIR camera backed off on each overview's line of sight. LWIR cells give the change against the threshold.",
                    color=TEXT, fontsize=LABEL_FONT, wrap=True)
    return save(figure, out / "detection_matrix.png", {"scene": scene, "columns": columns, "cells": cells, "sites": keys, "rule_of_record": rule_of_record,
                                                       "rules": {r: rule_title(r, rule_of_record) for r in RULE_TITLES}}), cells


def pd_read(path: Path) -> list[dict]:
    """Rows of a CSV table as dictionaries."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
