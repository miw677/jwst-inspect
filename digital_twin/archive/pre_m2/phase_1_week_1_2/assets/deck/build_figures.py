#!/usr/bin/env python3
"""Build the dark-theme figures for the Group 1 cross-team update deck from one run's stored artifacts."""

import hashlib
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless render, no display on the workstation
import matplotlib.pyplot as plt  # deck figures
import numpy as np  # annotator arrays and statistics
from matplotlib.patches import Patch  # legend proxies


def knob(name: str, default: str) -> str:
    return os.environ.get(name, default)


P1_ROOT = Path(knob("DT_P1_ROOT", "/data/groups/digital_twin/phase_1_week_1_2"))
RUN_ID = knob("DECK_RUN_ID", "20260803T211030Z_full_scientific")
RUN_ROOT = P1_ROOT / "runs" / RUN_ID
OUT_DIR = Path(knob("DECK_OUT_DIR", str(P1_ROOT / "docs" / "assets")))
FIG_DIR = RUN_ROOT / "outputs" / "figures"
CAP_DIR = RUN_ROOT / "outputs" / "capture"
REP_DIR = RUN_ROOT / "outputs" / "reports"
TEX_DIR = RUN_ROOT / "materials" / "textures_model_a"
IFACE_DIR = RUN_ROOT / "interface"
DOCS_DIR = RUN_ROOT / "docs"
PAIR_DIR = P1_ROOT / "assets" / "deck" / "paired_render"
MAP_ROLES = P1_ROOT / "assets" / "deck" / "map_roles.json"
RAW_USDC = Path(knob("DECK_RAW_USDC", "/data/shared/raw/jwst_geometry/model_a/nasa-jwst-model-a.usdc"))
SRC_IMAGES = Path(knob("DECK_SRC_IMAGES", "/data/shared/raw/jwst_geometry/model_a/src/sourceimages"))

DPI = int(knob("DECK_DPI", "170"))
BG = knob("DECK_BG", "#121212")
FG = knob("DECK_FG", "#e8e8e8")
ACCENT = knob("DECK_ACCENT", "#76b900")
GRID = knob("DECK_GRID", "#3a3a3a")
WARN = knob("DECK_WARN", "#d94f3d")
AMBER = knob("DECK_AMBER", "#d9a13d")
OVERLAY_ALPHA = float(knob("DECK_OVERLAY_ALPHA", "0.55"))
LABEL_MIN_PX = int(knob("DECK_LABEL_MIN_PX", "900"))
GAMMA_BOOST = float(knob("DECK_GAMMA_BOOST", "3.2"))
SEED = int(knob("GLOBAL_SEED", "50"))

# stage prim root as authored in the render scene; component_instances.json records the source-layer root
STAGE_PREFIX = knob("DECK_STAGE_PREFIX", "/World/Target")
SOURCE_PREFIX = knob("DECK_SOURCE_PREFIX", "/root")

plt.rcParams.update({
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
    "axes.facecolor": BG,
    "axes.edgecolor": GRID,
    "axes.labelcolor": FG,
    "text.color": FG,
    "xtick.color": FG,
    "ytick.color": FG,
    "grid.color": GRID,
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "legend.facecolor": "#1a1a1a",
    "legend.edgecolor": GRID,
    "font.family": "DejaVu Sans",
})

WRITTEN: list[dict] = []


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record(path: Path, sources: list[str], numbers: dict) -> None:
    """Write the sidecar that carries the numbers a figure shows and where they came from."""
    side = path.with_suffix(path.suffix + ".sidecar.json")
    payload = {
        "figure": path.name,
        "run_id": RUN_ID,
        "generator": "assets/deck/build_figures.py",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
        "seed": SEED,
        "dpi": DPI,
        "sources": sources,
        "data": numbers,
        "sha256": sha256_of(path),
    }
    side.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    WRITTEN.append({"figure": path.name, "bytes": path.stat().st_size, "sha256": payload["sha256"][:16]})
    print(f"build_figures: wrote {path.name} {path.stat().st_size} bytes sha {payload['sha256'][:16]} sidecar {side.name}", flush=True)


def load_sidecar(name: str) -> dict:
    path = FIG_DIR / f"{name}.png.sidecar.json"
    assert path.is_file(), f"missing source sidecar {path}"
    return json.loads(path.read_text())["data"]


def save(fig, name: str, sources: list[str], numbers: dict) -> None:
    out = OUT_DIR / name
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=0.06, facecolor=BG)
    plt.close(fig)
    record(out, sources, numbers)


def rel(path: Path) -> str:
    """Path as recorded in a sidecar: relative inside the phase tree, absolute for the shared raw sources."""
    return str(path.relative_to(P1_ROOT)) if path.is_relative_to(P1_ROOT) else str(path)


def hero_render() -> None:
    """The reconstructed observatory at the run's mirror-class camera, path traced on the composed stage at hero resolution."""
    side = json.loads((PAIR_DIR / "paired_render.sidecar.json").read_text())["hero"]
    src = PAIR_DIR / "out" / "hero_mirror_textured"
    rgb = premultiplied(src / "rgb_f000.npy")
    seg = np.load(src / "instance_id_segmentation_f000.npy")
    box = content_box(seg != 0, float(knob("DECK_HERO_PAD_FRAC", "0.004")))
    h, w = box[0].stop - box[0].start, box[1].stop - box[1].start
    print(f"build_figures: hero {rgb.shape} at {side['spp']} spp, crop {w}x{h}, subject mean {rgb[box].mean():.3f}", flush=True)
    fig, ax = plt.subplots(figsize=(9.3, 9.3 * h / w))
    ax.imshow(gamma(rgb[box], float(knob("DECK_HERO_GAMMA", "1.6"))))
    ax.axis("off")
    ax.set_position((0, 0, 1, 1))
    classes = {c["class"]: c for c in load_sidecar("class_targeted_views")["classes"]}
    c = classes["primary_mirror_segment"]
    save(fig, "hero_primary_mirror.png", [rel(src / "rgb_f000.npy"), rel(PAIR_DIR / "paired_render.sidecar.json")], {
        "class": "primary_mirror_segment", "stage": side["stage"],
        "width": side["width"], "height": side["height"], "spp": side["spp"], "wall_s": side["wall_s"],
        "az_deg": c["az_deg"], "elev_deg": c["elev_deg"],
        "instances_in_class": c["instances_in_class"],
        "crop_box_x0y0x1y1": [box[1].start, box[0].start, box[1].stop, box[0].stop],
    })


def content_box(mask: np.ndarray, frac: float = None) -> tuple[slice, slice]:
    """Bounding box of a subject mask with a fractional pad, so print space goes to the subject."""
    ys, xs = np.nonzero(mask)
    frac = float(knob("DECK_CONTENT_PAD_FRAC", "0.06")) if frac is None else frac
    pad_y, pad_x = int(mask.shape[0] * frac), int(mask.shape[1] * frac)
    y0, y1 = max(int(ys.min()) - pad_y, 0), min(int(ys.max()) + pad_y + 1, mask.shape[0])
    x0, x1 = max(int(xs.min()) - pad_x, 0), min(int(xs.max()) + pad_x + 1, mask.shape[1])
    print(f"build_figures: content box x {x0}-{x1} y {y0}-{y1} of {mask.shape[1]}x{mask.shape[0]}, subject frac {mask.mean():.3f}", flush=True)
    return slice(y0, y1), slice(x0, x1)


def mirror_instances() -> list[dict]:
    return [r for r in json.load((REP_DIR / "component_instances.json").open())["instances"]
            if r["semantic_class"] == "primary_mirror_segment"]


def mirror_masks(view: Path) -> tuple[np.ndarray, list[tuple[dict, np.ndarray]]]:
    """Per-instance mirror-segment masks in a class-targeted view, plus their union.

    The class views carry instance ids only, so masks come from the recorded prim paths rather than
    from a semantic layer.
    """
    ids = np.load(view / "instance_id_segmentation_f000.npy")
    id_to_label = json.loads((view / "instance_id_segmentation_f000_info.json").read_text())["idToLabels"]
    per = []
    union = np.zeros(ids.shape, bool)
    for inst in mirror_instances():
        stage_path = inst["root_path"].replace(SOURCE_PREFIX, STAGE_PREFIX, 1)
        mask = np.isin(ids, list(instance_render_ids(stage_path, id_to_label)))
        per.append((inst, mask))
        union |= mask
    assert union.any(), f"no mirror-segment pixels resolved in {view}"
    return union, per


def instance_render_ids(stage_path: str, id_to_label: dict) -> set[int]:
    """Render ids for one component instance; its meshes are siblings named <leaf> and <leaf>b under one parent."""
    parent, leaf = stage_path.rsplit("/", 1)
    names = (leaf, leaf + knob("DECK_SIBLING_SUFFIX", "b"))
    return {int(i) for i, p in id_to_label.items()
            if p.startswith(parent + "/") and any(c in names for c in p[len(parent) + 1:].split("/"))}


def class_views_3up() -> None:
    """Three class-targeted path-traced views, each framed by measurement rather than by eye."""
    classes = {c["class"]: c for c in load_sidecar("class_targeted_views")["classes"]}
    picks = knob("DECK_CLASS_PICKS", "sunshield_layer,instrument_housing,truss").split(",")
    fig, axes = plt.subplots(1, len(picks), figsize=(9.2, 3.5))
    numbers = []
    for ax, name in zip(axes, picks):
        c = classes[name]
        img = plt.imread(CAP_DIR / c["view"] / "rgb_f000.png")
        ax.imshow(img)
        ax.set_title(f"{name.replace('_', ' ')}\nazimuth {c['az_deg']:.0f}, elevation {c['elev_deg']:.0f}, "
                     f"{c['target_frac'] * 100:.1f} percent of frame", pad=4, fontsize=7.8)
        ax.axis("off")
        numbers.append({"class": name, "view": c["view"], "target_frac": c["target_frac"],
                        "az_deg": c["az_deg"], "elev_deg": c["elev_deg"]})
    fig.suptitle("Camera placement solved per class: the camera searches directions and closes in until the class owns its "
                 "target share of pixels, and stops before it touches a frame edge", fontsize=8.4, y=1.0)
    save(fig, "class_views_3up.png", [rel(CAP_DIR / classes[p]["view"] / "rgb_f000.png") for p in picks],
         {"classes": numbers})


def annotator_stack() -> None:
    """The five annotator channels Group 2 consumes, from one path-traced frame."""
    src = CAP_DIR / "mosaic_pt"
    rgb = plt.imread(src / "rgb_f000.png")[:, :, :3]
    sem = np.load(src / "semantic_segmentation_f000.npy")
    inst = np.load(src / "instance_segmentation_f000.npy")
    depth = np.load(src / "distance_to_camera_f000.npy")
    normals = np.load(src / "normals_f000.npy")
    sem_labels = {int(k): v["class"] for k, v in
                  json.loads((src / "semantic_segmentation_f000_info.json").read_text())["idToLabels"].items()}
    finite = np.isfinite(depth)
    bg_ids = {i for i, n in sem_labels.items() if n in ("BACKGROUND", "UNLABELLED")}
    subject = ~np.isin(sem, list(bg_ids))
    print(f"build_figures: annotators rgb{rgb.shape} sem {len(sem_labels)} classes, subject frac {subject.mean():.4f}, depth finite {finite.mean():.3f}", flush=True)

    # the subject holds 3 percent of the full frame; crop to its bounds so the annotator channels are legible
    ys, xs = np.nonzero(subject)
    pad = int(knob("DECK_CROP_PAD_PX", "18"))
    y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, sem.shape[0])
    x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, sem.shape[1])
    crop = (slice(y0, y1), slice(x0, x1))
    print(f"build_figures: crop to subject bounds x {x0}-{x1} y {y0}-{y1} from {sem.shape[1]}x{sem.shape[0]}", flush=True)

    fig, axes = plt.subplots(1, 5, figsize=(9.4, 2.5))
    shown_rgb = np.clip(rgb[crop] ** (1.0 / GAMMA_BOOST), 0, 1)
    axes[0].imshow(shown_rgb)
    axes[0].set_title(f"Path-traced RGB\ngamma {GAMMA_BOOST:.1f} for print", pad=4)

    present = [int(i) for i in np.unique(sem[crop]) if int(i) in sem_labels]
    classes = [i for i in present if i not in bg_ids]
    cmap_sem = plt.get_cmap(knob("DECK_SEM_CMAP", "tab10"), max(len(classes), 2))
    sem_rgb = np.zeros((*sem[crop].shape, 3), dtype=np.float32)
    for n, i in enumerate(classes):
        sem_rgb[sem[crop] == i] = cmap_sem(n)[:3]
    axes[1].imshow(sem_rgb, interpolation="nearest")
    axes[1].set_title(f"Semantic classes\n{len(classes)} present in view", pad=4)

    uniq = [int(i) for i in np.unique(inst[crop])]
    cmap_inst = plt.get_cmap(knob("DECK_INSTANCE_CMAP", "turbo"))
    order = np.random.default_rng(SEED).permutation(len(uniq))
    inst_rgb = np.zeros((*inst[crop].shape, 3), dtype=np.float32)
    for n, i in enumerate(uniq):
        inst_rgb[inst[crop] == i] = cmap_inst((order[n] + 0.5) / len(uniq))[:3]
    inst_rgb[~subject[crop]] = 0.0
    axes[2].imshow(inst_rgb, interpolation="nearest")
    axes[2].set_title(f"Instance ids\n{len(uniq)} ids in view", pad=4)

    depth_shown = np.where(finite[crop] & subject[crop], depth[crop], np.nan)
    cmap_depth = plt.get_cmap(knob("DECK_DEPTH_CMAP", "viridis")).copy()
    cmap_depth.set_bad(BG)
    axes[3].imshow(depth_shown, cmap=cmap_depth, interpolation="nearest")
    axes[3].set_title(f"Depth, metric\n{np.nanmin(depth_shown):.1f} to {np.nanmax(depth_shown):.1f} units", pad=4)

    norm_rgb = np.clip((normals[crop][:, :, :3] + 1.0) / 2.0, 0, 1)
    norm_rgb[~subject[crop]] = 0.0
    axes[4].imshow(norm_rgb, interpolation="nearest")
    axes[4].set_title("Surface normals\nxyz mapped to rgb", pad=4)

    for ax in axes:
        ax.axis("off")
    save(fig, "annotator_stack.png",
         [rel(src / f) for f in ("rgb_f000.png", "semantic_segmentation_f000.npy", "instance_segmentation_f000.npy",
                                 "distance_to_camera_f000.npy", "normals_f000.npy")],
         {"semantic_classes_in_view": [sem_labels[i] for i in classes], "instance_ids_in_view": len(uniq),
          "subject_frac_of_full_frame": float(subject.mean()),
          "depth_finite_frac": float(finite.mean()),
          "depth_min_units": float(np.nanmin(depth_shown)), "depth_max_units": float(np.nanmax(depth_shown)),
          "full_resolution": [int(rgb.shape[1]), int(rgb.shape[0])],
          "crop_box_x0y0x1y1": [x0, y0, x1, y1], "gamma_boost": GAMMA_BOOST})


def gamma(img: np.ndarray, g: float = None) -> np.ndarray:
    """Lift a path-traced frame for print; the renderer output is correct but far too dark on paper."""
    return np.clip(img ** (1.0 / (GAMMA_BOOST if g is None else g)), 0, 1)


def premultiplied(npy: Path) -> np.ndarray:
    """Load a captured RGBA frame the way the capture suite writes its PNG, with alpha applied."""
    arr = np.load(npy)
    if arr.shape[-1] == 4:
        return (arr[..., :3].astype(np.float32) * (arr[..., 3:4].astype(np.float32) / 255.0)) / 255.0
    return arr[..., :3].astype(np.float32) / 255.0


def material_pair() -> None:
    """Input and result of the appearance reconstruction: the same stage, camera and light, with and without the authored texture bindings."""
    side = json.loads((PAIR_DIR / "paired_render.sidecar.json").read_text())
    m = side["metrics"]
    frames = {k: premultiplied(PAIR_DIR / "out" / f"material_pair_{k}" / "rgb_f000.npy") for k in ("untextured", "textured")}
    seg = np.load(PAIR_DIR / "out" / "material_pair_textured" / "instance_id_segmentation_f000.npy")
    box = content_box(seg != 0, float(knob("DECK_PAIR_PAD_FRAC", "0.012")))
    h, w = box[0].stop - box[0].start, box[1].stop - box[1].start
    print(f"build_figures: material pair subject {m['subject_frac_of_frame'] * 100:.1f} percent of frame, ssim {m['subject_ssim']:.4f}", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(9.3, 9.3 / 2 * h / w + 0.75))
    captions = [
        ("Input: NASA-derived geometry before the overlay", "47 materials, no image bound to any of them"),
        ("Result: authored material layer composed", "10 recovered maps on 1,516 of 1,601 mesh objects"),
    ]
    for ax, key, (title, sub) in zip(axes, ("untextured", "textured"), captions):
        ax.imshow(gamma(frames[key][box], 1.8))
        ax.set_title(f"{title}\n{sub}", pad=5, fontsize=8.4)
        ax.axis("off")
    fig.suptitle(f"Same stage, camera, light and {side['render']['spp']} samples per pixel: only the material layer differs.\n"
                 f"Structural similarity over the spacecraft {m['subject_ssim']:.3f}, mean absolute difference {m['subject_mean_abs_diff']:.0f} of 255.",
                 fontsize=8.6, y=1.0)
    save(fig, "material_pair.png",
         [rel(PAIR_DIR / "paired_render.sidecar.json")] + [rel(PAIR_DIR / "out" / f"material_pair_{k}" / "rgb_f000.npy") for k in frames],
         {"metrics": m, "render": side["render"], "stages": side["stages"], "references": side["references"],
          "crop_box_x0y0x1y1": [box[1].start, box[0].start, box[1].stop, box[0].stop]})


def map_bindings() -> dict:
    """Which converted map each authored material override binds, read back out of the material layer."""
    import re

    text = (TEX_DIR / "model_a_materials.usda").read_text()
    bound: dict[str, list[str]] = {}
    for name, body in re.findall(r'over "(James_Webb[^"]+)"\n        \{(.*?)\n        \}', text, re.S):
        found = re.search(r"inputs:file = @\./([^@]+)@", body)
        if found:
            bound.setdefault(found.group(1), []).append(name.replace("James_Webb_Space_Telescope_", ""))
    return bound


def conversion_proof() -> None:
    """Input, operation and result of the format conversion, with the difference panel that proves nothing changed."""
    import OpenImageIO as oiio

    name = knob("DECK_PROOF_MAP", "09_jwst_a_refl_gold01")
    src, dst = SRC_IMAGES / f"{name}.iff", TEX_DIR / f"{name}.png"
    assert src.is_file() and dst.is_file(), f"missing conversion pair {src} {dst}"
    rows = {r["src"]: r for r in json.loads(json.dumps(list(__import__("csv").DictReader((TEX_DIR / "conversion_manifest.csv").open()))))}
    row = rows[f"{name}.iff"]
    a = oiio.ImageBuf(str(src)).get_pixels(oiio.FLOAT)[:, :, :3]
    b = oiio.ImageBuf(str(dst)).get_pixels(oiio.FLOAT)[:, :, :3]
    diff = np.abs(a - b)
    measured = float(diff.max())
    print(f"build_figures: conversion proof on {name}, max abs diff {measured:.3e}, manifest says {row['pixel_max_abs_diff']}", flush=True)
    assert measured == 0.0, f"the shipped map differs from its source by {measured}; the conversion claim would be false"

    fig, axes = plt.subplots(1, 3, figsize=(9.3, 3.6))
    for ax, img, title in zip(
        axes, (a, b, diff),
        (f"Input: Maya IFF\nreadable by Maya and OpenImageIO\n{row['width']}x{row['height']}, {row['src_pixel_type']}, sha {row['src_sha256'][:8]}",
         f"Result: PNG tagged {row['target_usd_colorspace']}\nsame resolution, sha {row['dst_sha256'][:8]}\nbyte-identical when regenerated",
         f"Absolute difference, not rescaled\nall pixels and channels compared\nlargest difference: {measured:.1f}")):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(title, fontsize=7.0, pad=5)
        ax.set_anchor("N")
        ax.axis("off")
    axes[2].text(0.5, 0.5, "no difference", transform=axes[2].transAxes, ha="center", va="center",
                 fontsize=13, color=ACCENT, fontweight="bold")
    fig.suptitle("Converting Maya IFF for OpenUSD and verifying that no pixels changed", fontsize=9, y=1.0)
    save(fig, "conversion_proof.png", [rel(src), rel(dst), rel(TEX_DIR / "conversion_manifest.csv")],
         {"map": name, "measured_max_abs_diff": measured, "manifest_row": row})


def map_atlas() -> None:
    """Every converted map with its observatory surface family and material coverage."""
    import csv as _csv

    bound = map_bindings()
    manifest = {r["dst"]: r for r in _csv.DictReader((TEX_DIR / "conversion_manifest.csv").open())}
    surfaces = json.loads(knob("DECK_MAP_SURFACES", json.dumps({
        "09_jwst_a_refl_pink01.png": "pink insulation blankets",
        "09_jwst_a_refl_black02.png": "black insulation and paint",
        "09_jwst_a_brushed02_1k.png": "brushed aluminum",
        "09_jwst_a_refl_gold01.png": "mirror gold",
        "09_jwst_a_refl_silver01.png": "silver insulation blankets",
        "09_jwst_a_shield_wrinkled_v4_2k.png": "sunshield membrane",
        "09_jwst_a_refl_beams01.exr": "carbon fiber beams",
        "09_jwst_a_refl_beams01.png": "carbon fiber beams",
        "09_jwst_a_sa_c3.png": "solar array cells",
        "09_jwst_a_ssm.png": "second-surface mirror ring",
        "09_jwst_a_sa_b3.png": "solar array cells",
        "09_jwst_a_f1_b_1k.png": "core cover blankets",
        "09_jwst_a_f3_b_1k.png": "secondary mirror",
    })))
    roles = {r["image"]: r for r in json.loads(MAP_ROLES.read_text())["images"]}
    # the overlay drives one shader input; a map whose original role was not color is standing in for another role
    honored = knob("DECK_BOUND_INPUT_ROLE", "color")
    shown = sorted(manifest, key=lambda k: (-len(bound.get(k, [])), k))
    cols = int(knob("DECK_ATLAS_COLS", "4"))
    rows = -(-len(shown) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(9.3, 2.85 * rows), layout="constrained")
    numbers = []
    import OpenImageIO as oiio

    for ax, name in zip(axes.ravel(), shown):
        # the scene-linear EXR is not a display format; matplotlib cannot open it, and it needs a transfer curve to be legible
        img = oiio.ImageBuf(str(TEX_DIR / name)).get_pixels(oiio.FLOAT)[:, :, :3]
        ax.imshow(np.clip(img if name.endswith(".png") else gamma(img, 2.2), 0, 1))
        mats = bound.get(name, [])
        role = roles.get(name.rsplit(".", 1)[0], {}).get("primary_role", "unknown").replace("colour", "color")
        surface = surfaces.get(name, "unassigned")
        state = f"now on {len(mats)} material(s)" if mats else "never bound"
        ax.set_title(f"{surface}\n{role} map, {state}\n{manifest[name]['width']} px, {name.replace('09_jwst_a_', '')}",
                     fontsize=6.2, pad=3, color=FG if mats else WARN)
        edge = ACCENT if mats and role == honored else (WARN if not mats else AMBER)
        for spine in ax.spines.values():
            spine.set_edgecolor(edge)
            spine.set_linewidth(1.2)
        ax.set_xticks([])
        ax.set_yticks([])
        numbers.append({"map": name, "materials": len(mats), "material_names": sorted(mats),
                        "width": int(manifest[name]["width"]), "height": int(manifest[name]["height"]),
                        "surface_family": surface, "original_role": role, "bound": bool(mats),
                        "role_honored": bool(mats) and role == honored})
    for ax in axes.ravel()[len(shown):]:
        ax.axis("off")
    kept = sum(1 for r in numbers if r["role_honored"])
    fig.suptitle(f"All {len(numbers)} recovered maps. Amber: bound, but to an input the original network never used it for "
                 f"({sum(1 for r in numbers if r['bound']) - kept} of {sum(1 for r in numbers if r['bound'])} bound maps).\n"
                 f"Green: bound and used as intended ({kept}). Red: not bound ({sum(1 for r in numbers if not r['bound'])}).",
                 fontsize=8.4)
    save(fig, "map_atlas.png", [rel(TEX_DIR / m) for m in shown] + [rel(TEX_DIR / "model_a_materials.usda"), rel(MAP_ROLES)],
         {"maps": numbers, "bound_maps": sum(1 for r in numbers if r["bound"]), "total_maps": len(numbers),
          "role_honored_maps": kept, "bound_input": "diffuseColor"})


def hierarchy_rows() -> list[dict]:
    """The delivered mesh roots and the component instance each one was resolved into."""
    import csv as _csv

    return list(_csv.DictReader((IFACE_DIR / "component_hierarchy.csv").open()))


def identity_resolution() -> None:
    """Input and result of entity resolution: the delivered mesh roots on the left, the physical components they resolve to on the right."""
    view = CAP_DIR / "class_view_primary_mirror_segment"
    rgb = plt.imread(view / "rgb_f000.png")[:, :, :3].astype(np.float32)
    ids = np.load(view / "instance_id_segmentation_f000.npy")
    id_to_label = json.loads((view / "instance_id_segmentation_f000_info.json").read_text())["idToLabels"]
    union, per_instance = mirror_masks(view)

    rows = [r for r in hierarchy_rows() if r["semantic_class"] == "primary_mirror_segment"]
    per_root = []
    for row in rows:
        stage_path = row["instance_root"].replace(SOURCE_PREFIX, STAGE_PREFIX, 1)
        mask = np.isin(ids, [int(i) for i, p in id_to_label.items() if p == stage_path or p.startswith(stage_path + "/")])
        per_root.append((row["instance_root"].rsplit("/", 1)[-1].replace("James_Webb_Space_Telescope_", ""), row["component_instance_id"], mask))
    visible_roots = sum(1 for *_, m in per_root if m.any())
    print(f"build_figures: identity, {len(per_root)} delivered roots ({visible_roots} visible) resolve to {len(per_instance)} instances", flush=True)

    # the two roots of one segment are the hexagon face and a thin rim, so the split only reads when zoomed onto a single segment
    first = per_instance[0][0]["component_instance_id"]
    pair = [(n, m) for n, cid, m in per_root if cid == first]
    assert len(pair) == 2, f"{first} should own 2 delivered roots, the hierarchy lists {len(pair)}"
    zoom = content_box(pair[0][1] | pair[1][1])
    cmap = plt.get_cmap(knob("DECK_INSTANCE_CMAP", "turbo"))
    zoomed = rgb.copy()
    for n, (_, mask) in enumerate(pair):
        color_value = np.array(cmap(0.15 + 0.7 * n)[:3], dtype=np.float32)
        zoomed[mask] = (1.0 - OVERLAY_ALPHA) * zoomed[mask] + OVERLAY_ALPHA * color_value

    box = content_box(union)
    tinted = rgb.copy()
    order = np.random.default_rng(SEED).permutation(len(per_instance))
    for n, (_, mask) in enumerate(per_instance):
        color_value = np.array(cmap((order[n] + 0.5) / len(per_instance))[:3], dtype=np.float32)
        tinted[mask] = (1.0 - OVERLAY_ALPHA) * tinted[mask] + OVERLAY_ALPHA * color_value

    fig, axes = plt.subplots(1, 3, figsize=(9.3, 3.75), gridspec_kw={"width_ratios": [1, 1.05, 1.32]})
    axes[0].imshow(np.clip(zoomed[zoom], 0, 1))
    axes[0].set_title("Input: one segment, two delivered roots\n"
                      + " and ".join(f"{n} ({int(m.sum())} px)" for n, m in pair), fontsize=7.5, pad=5)

    ax = axes[1]
    for n, (_, cid, _) in enumerate(per_root):
        y = 1.0 - (n + 0.5) / len(per_root)
        ax.add_patch(plt.Rectangle((0.04, y - 0.009), 0.16, 0.018, facecolor=cmap(0.15 + 0.7 * (n % 2)), edgecolor="none"))
        target = 1.0 - (int(cid.rsplit("_", 1)[1]) - 0.5) / len(per_instance)
        ax.plot([0.20, 0.62], [y, target], color=GRID, linewidth=0.6)
    for n in range(len(per_instance)):
        y = 1.0 - (n + 0.5) / len(per_instance)
        ax.add_patch(plt.Rectangle((0.62, y - 0.014), 0.2, 0.028, facecolor=ACCENT, edgecolor="none"))
    ax.text(0.12, 1.035, f"{len(per_root)} roots", ha="center", fontsize=7.2, color=FG)
    ax.text(0.72, 1.035, f"{len(per_instance)} components", ha="center", fontsize=7.2, color=ACCENT)
    ax.text(0.41, -0.055, "join on: name capture AND bound material", ha="center", fontsize=7.0, color=FG)
    ax.set_xlim(0, 0.92)
    ax.set_ylim(-0.1, 1.08)
    ax.set_title("Operation: two independent properties\nmust agree before two roots become one part", fontsize=7.5, pad=5)

    axes[2].imshow(np.clip(tinted[box], 0, 1))
    for inst, mask in per_instance:
        if int(mask.sum()) < LABEL_MIN_PX:
            continue
        ys, xs = np.nonzero(mask)
        axes[2].text(xs.mean() - box[1].start, ys.mean() - box[0].start, inst["component_instance_id"].split("_")[-1],
                     ha="center", va="center", fontsize=7.6, color="#101010", fontweight="bold",
                     bbox=dict(boxstyle="circle,pad=0.16", facecolor="#f0f0f0", edgecolor="none", alpha=0.9))
    axes[2].set_title(f"Result: {len(per_instance)} addressable mirror segments\nnumbered, each one separable in the label channel", fontsize=7.5, pad=5)
    for ax in axes:
        ax.set_anchor("N")
        ax.axis("off")
    fig.suptitle("Entity resolution: what the file delivers is not what the spacecraft has", fontsize=8.8, y=1.0)
    save(fig, "identity_resolution.png",
         [rel(view / "rgb_f000.png"), rel(view / "instance_id_segmentation_f000.npy"), rel(IFACE_DIR / "component_hierarchy.csv"), rel(REP_DIR / "component_instances.json")],
         {"delivered_roots": len(per_root), "roots_visible": visible_roots, "resolved_instances": len(per_instance),
          "zoomed_instance": first, "zoomed_root_pixels": {n: int(m.sum()) for n, m in pair},
          "instances": [{"instance": i["component_instance_id"], "meshes": i["meshes"], "roots": i["roots"], "pixels": int(m.sum())} for i, m in per_instance],
          "overlay_alpha": OVERLAY_ALPHA,
          "crop_box_x0y0x1y1": [box[1].start, box[0].start, box[1].stop, box[0].stop]})


def class_coverage() -> None:
    """What the semantic labeling reaches and what it does not, measured on one frame."""
    src = CAP_DIR / "mosaic_pt"
    rgb = plt.imread(src / "rgb_f000.png")[:, :, :3].astype(np.float32)
    sem = np.load(src / "semantic_segmentation_f000.npy")
    inst = np.load(src / "instance_segmentation_f000.npy")
    labels = {int(k): v["class"] for k, v in json.loads((src / "semantic_segmentation_f000_info.json").read_text())["idToLabels"].items()}
    bg = {i for i, n in labels.items() if n in ("BACKGROUND", "UNLABELLED")}
    geometry = inst != 0
    classed = geometry & ~np.isin(sem, list(bg))
    unclassed = geometry & ~classed
    taxonomy = json.loads((REP_DIR / "results.json").read_text())["taxonomy"]
    meshes_total = int(knob("DECK_MESH_TOTAL", "1601"))
    unmatched_meshes = int(round(taxonomy["unmatched_mesh_rate"] * meshes_total))
    print(f"build_figures: coverage, geometry {geometry.mean():.4f} of frame, classed {classed.sum() / max(geometry.sum(), 1):.3f} of it, {unmatched_meshes} of {meshes_total} meshes unmatched", flush=True)

    ys, xs = np.nonzero(geometry)
    pad = int(knob("DECK_CROP_PAD_PX", "18"))
    crop = (slice(max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, sem.shape[0])),
            slice(max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, sem.shape[1])))

    present = [i for i in np.unique(sem[crop]) if int(i) in labels and int(i) not in bg]
    cmap = plt.get_cmap(knob("DECK_SEM_CMAP", "tab10"), max(len(present), 2))
    sem_rgb = np.zeros((*sem[crop].shape, 3), dtype=np.float32)
    for n, i in enumerate(present):
        sem_rgb[sem[crop] == int(i)] = cmap(n)[:3]
    gap_rgb = np.clip(gamma(rgb[crop]) * 0.3, 0, 1)
    gap_rgb[unclassed[crop]] = np.array([0.851, 0.310, 0.239], dtype=np.float32)

    fig, axes = plt.subplots(1, 3, figsize=(9.3, 3.0), layout="constrained")
    axes[0].imshow(gamma(rgb[crop]))
    axes[0].set_title(f"Input: {meshes_total} mesh objects,\nnot one of them labeled", fontsize=7.6, pad=4)
    axes[1].imshow(sem_rgb, interpolation="nearest")
    axes[1].set_title(f"Result: {len(present)} classes assigned\nby matching the delivered names", fontsize=7.6, pad=4)
    axes[2].imshow(gap_rgb, interpolation="nearest")
    axes[2].set_title(f"Remainder: no rule claims these\n{unmatched_meshes} of {meshes_total} meshes, {taxonomy['unmatched_mesh_rate'] * 100:.1f} percent",
                      fontsize=7.6, pad=4, color=WARN)
    for ax in axes:
        ax.set_anchor("N")
        ax.axis("off")
    fig.legend(handles=[Patch(facecolor=cmap(n), label=labels[int(i)].replace("_", " ")) for n, i in enumerate(present)],
               ncol=6, fontsize=6.2, loc="outside lower center", labelcolor=FG, framealpha=0.85)
    fig.suptitle("Semantic labeling recovers the current classes and leaves a measured, named gap", fontsize=8.6)
    save(fig, "class_coverage.png",
         [rel(src / "rgb_f000.png"), rel(src / "semantic_segmentation_f000.npy"), rel(src / "instance_segmentation_f000.npy"), rel(REP_DIR / "results.json")],
         {"classes_in_view": [labels[int(i)] for i in present], "classes_total": taxonomy["classes_seen"],
          "unmatched_mesh_rate": taxonomy["unmatched_mesh_rate"], "unmatched_meshes": unmatched_meshes,
          "meshes_total": meshes_total, "unmatched_prims": taxonomy["unmatched_prims"],
          "geometry_frac_of_frame": float(geometry.mean()),
          "classed_frac_of_geometry": float(classed.sum() / max(geometry.sum(), 1))})


def landmark_measurement() -> None:
    """How one mirror segment becomes a number: raw vertices, fitted plane and hull, then the width the scale is solved from."""
    from pxr import Usd, UsdGeom
    from scipy.spatial import ConvexHull

    data = load_sidecar("scale_residuals")
    marks = {r["landmark"]: r for r in data["landmarks"]}
    inst = mirror_instances()[0]
    seg_key = knob("DECK_LANDMARK", f"{inst['component_instance_id']} flat-to-flat")
    shield_key = knob("DECK_LANDMARK_FAIL", "sunshield deployed length")
    stage = Usd.Stage.Open(str(RAW_USDC))
    parent_path, leaf = inst["root_path"].rsplit("/", 1)
    parent = stage.GetPrimAtPath(parent_path)
    assert parent and parent.IsValid(), f"cannot reach {parent_path} in {RAW_USDC}"
    # exact sibling names only: this instance owns <leaf> and <leaf>b, and a substring test here would also swallow mirror11 and mirror1b1
    roots = [c for c in parent.GetChildren() if c.GetName() in (leaf, leaf + knob("DECK_SIBLING_SUFFIX", "b"))]
    assert len(roots) == inst["roots"], f"{inst['component_instance_id']} should own {inst['roots']} roots, matched {len(roots)}"
    cache = UsdGeom.XformCache()
    pts = []
    for root in roots:
        for child in Usd.PrimRange(root):
            if not child.IsA(UsdGeom.Mesh):
                continue
            xf = cache.GetLocalToWorldTransform(child)
            pts.extend([xf.Transform(p) for p in UsdGeom.Mesh(child).GetPointsAttr().Get() or []])
    pts = np.array([[p[0], p[1], p[2]] for p in pts], dtype=np.float64)
    assert len(pts) > 8, f"only {len(pts)} vertices reached for {inst['component_instance_id']}"

    centre = pts.mean(axis=0)
    _, _, vh = np.linalg.svd(pts - centre, full_matrices=False)
    basis, normal = vh[:2], vh[2]
    flat = (pts - centre) @ basis.T
    hull = ConvexHull(flat)
    poly = flat[hull.vertices]
    # rotating calipers: the flat-to-flat width is the smallest support width over every hull edge
    widths = []
    for i in range(len(poly)):
        edge = poly[(i + 1) % len(poly)] - poly[i]
        axis = np.array([-edge[1], edge[0]]) / max(np.linalg.norm(edge), 1e-12)
        proj = poly @ axis
        widths.append(proj.max() - proj.min())
    width = float(min(widths))
    diameter = float(max(np.linalg.norm(poly[i] - poly[j]) for i in range(len(poly)) for j in range(i + 1, len(poly))))
    print(f"build_figures: {inst['component_instance_id']} from {len(pts)} vertices, plane residual {np.abs((pts - centre) @ normal).max():.2e}, width {width:.4f}, aspect {diameter / width:.4f}", flush=True)
    tol = float(knob("DECK_LANDMARK_REDO_TOL", "0.01"))
    stored = marks[seg_key]
    assert abs(width - stored["measured_units"]) <= tol, f"redoing the measurement here gives {width:.4f} where the run stored {stored['measured_units']}; the figure would contradict the report"

    fig, axes = plt.subplots(1, 4, figsize=(9.3, 2.85), layout="constrained")
    axes[0].scatter(pts[:, 0], pts[:, 1], s=3, color=ACCENT, alpha=0.7)
    axes[0].set_title(f"Input: {len(pts)} world vertices\nof one delivered segment", fontsize=7.6)
    axes[0].set_xlabel("stage x")
    axes[0].set_ylabel("stage y")
    axes[0].set_aspect("equal")

    axes[1].scatter(flat[:, 0], flat[:, 1], s=3, color=FG, alpha=0.5)
    axes[1].plot(np.append(poly[:, 0], poly[0, 0]), np.append(poly[:, 1], poly[0, 1]), color=ACCENT, linewidth=1.5)
    axes[1].set_title(f"Fit a plane, project, hull it\n{len(poly)} hull vertices", fontsize=7.6)
    axes[1].set_aspect("equal")

    axes[2].plot(np.append(poly[:, 0], poly[0, 0]), np.append(poly[:, 1], poly[0, 1]), color=ACCENT, linewidth=1.5)
    axes[2].annotate("", xy=(poly[:, 0].min(), 0), xytext=(poly[:, 0].min() + width, 0),
                     arrowprops=dict(arrowstyle="<->", color=FG, linewidth=1.2))
    axes[2].text(poly[:, 0].min() + width / 2, width * 0.06, f"{width:.4f} units", ha="center", fontsize=7.4, color=FG)
    axes[2].set_title(f"Result: {width:.3f} units across the flats\nagainst NASA's published {stored['published_m']} m", fontsize=7.6)
    axes[2].set_aspect("equal")
    for ax in axes[:3]:
        ax.grid(alpha=0.2, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=6.2)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    gate = float(knob("DECK_SHAPE_GATE_FRAC", "0.05")) * 100
    ideal = 2.0 / np.sqrt(3.0)
    bars = [(seg_key, marks[seg_key]), (shield_key, marks[shield_key])]
    vals = [abs(m["shape_err"]) * 100 for _, m in bars]
    axes[3].bar(["mirror\nsegment", "sunshield\nlayer"], vals, color=[ACCENT if v <= gate else WARN for v in vals], width=0.55)
    axes[3].axhline(gate, color=WARN, linestyle=":", linewidth=1.2)
    for n, v in enumerate(vals):
        axes[3].text(n, v + gate * 0.05, f"{v:.2f}%", ha="center", fontsize=7.4, color=FG)
    axes[3].set_ylabel("shape error, percent")
    axes[3].set_title(f"Shape gate at {gate:.0f} percent decides\nwhich landmark may set the scale", fontsize=7.6)
    axes[3].grid(axis="y", alpha=0.2, linewidth=0.5)
    axes[3].set_axisbelow(True)
    for spine in ("top", "right"):
        axes[3].spines[spine].set_visible(False)
    fig.suptitle(f"Measuring physical scale: best fit {data['best_fit_mpu']:.4f} meters per stage unit", fontsize=8.8)
    save(fig, "landmark_measurement.png", [rel(REP_DIR / "component_instances.json"), rel(FIG_DIR / "scale_residuals.png.sidecar.json"), str(RAW_USDC)],
         {"instance": inst["component_instance_id"], "vertices": int(len(pts)), "hull_vertices": int(len(poly)),
          "measured_width_units": width, "measured_diameter_units": diameter, "measured_aspect": diameter / width,
          "ideal_hexagon_aspect": float(ideal), "best_fit_mpu": data["best_fit_mpu"],
          "shape_gate_percent": gate, "landmarks": {k: marks[k] for k, _ in bars}})


def zone_derivation() -> None:
    """Input, derivation and result of the safety geometry: measured envelope, the shells it implies, the shells in the scene."""
    import yaml

    import re

    zones = yaml.safe_load((P1_ROOT / "docs" / "zone_knobs.yaml").read_text())
    envelope = float(zones["measured_envelope_units"])
    radii = [(z["zone_prim"], float(z["value"]), z["derivation"]) for z in zones["zones"] if z["dimension"] == "radius"]
    radii.sort(key=lambda r: r[1])
    # the yaml is a planning note from an earlier run, so every radius it states is checked against the authored prim before it reaches a figure
    layer = (RUN_ROOT / "usd_files" / "semantics_model_a.usda").read_text()
    authored = {}
    for block in re.split(r"\n\s*def ", layer):
        head = re.match(r'\w+ "(\w+)"', block)
        found = re.search(r"double radius = ([\d.]+)", block)
        if head and found:
            authored[head.group(1)] = float(found.group(1))
    for name, value, _ in radii:
        assert round(authored[name], 3) == round(value, 3), f"{name} is {value} in the planning note but {authored.get(name)} in the authored layer"
    print(f"build_figures: zones from envelope {envelope} units: " + ", ".join(f"{n} {v:.3f}" for n, v, _ in radii), flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(9.3, 3.3), layout="constrained")
    ax = axes[0]
    ax.add_patch(plt.Circle((0, 0), envelope, fill=False, edgecolor=ACCENT, linewidth=1.6))
    ax.plot([-envelope / np.sqrt(2)] * 2 + [envelope / np.sqrt(2)] * 2 + [-envelope / np.sqrt(2)],
            [-envelope / np.sqrt(2), envelope / np.sqrt(2), envelope / np.sqrt(2), -envelope / np.sqrt(2), -envelope / np.sqrt(2)],
            color=FG, linewidth=1.0, linestyle="--")
    ax.text(0, envelope * 1.08, f"envelope radius {envelope:.4f} units", ha="center", fontsize=7.4, color=ACCENT)
    ax.set_xlim(-envelope * 1.5, envelope * 1.5)
    ax.set_ylim(-envelope * 1.35, envelope * 1.35)
    ax.set_aspect("equal")
    ax.set_title("Input: half the diagonal of the\nmeasured bounding box", fontsize=7.8)

    ax = axes[1]
    outer = max(v for _, v, _ in radii)
    cmap = plt.get_cmap(knob("DECK_ZONE_CMAP", "YlGn"))
    for n, (name, value, _derivation) in enumerate(reversed(radii)):
        col = cmap(0.35 + 0.5 * n / max(len(radii) - 1, 1))
        ax.add_patch(plt.Circle((0, 0), value, fill=False, edgecolor=col, linewidth=1.5))
        angle = np.radians(52 - 20 * n)
        tip = (value * np.cos(angle), value * np.sin(angle))
        ax.plot([0, tip[0]], [0, tip[1]], color=col, linewidth=0.5, linestyle=":")
        ax.text(tip[0], tip[1], f" {name} {value:.3f}", fontsize=6.4, color=col, va="center", ha="left")
    ax.add_patch(plt.Circle((0, 0), envelope, facecolor=ACCENT, alpha=0.22, edgecolor=ACCENT, linewidth=1.0))
    ax.set_xlim(-outer * 1.1, outer * 2.0)
    ax.set_ylim(-outer * 1.1, outer * 1.1)
    ax.set_aspect("equal")
    ax.set_title("Derivation: draft ratios from staged references\napplied to that measured envelope", fontsize=7.8)

    for a in axes[:2]:
        a.set_xticks([])
        a.set_yticks([])
        for spine in a.spines.values():
            spine.set_edgecolor(GRID)

    # the shells carry purpose guide, so they never appear in a render; the artifact Group 3 consumes is the authored declaration
    scope = layer[layer.index('def Scope "SafetyZones"'):]
    scope = scope[:scope.index("\n    }\n") + 6]
    axes[2].text(0.0, 1.0, "\n".join(l[4:] for l in scope.splitlines())[:900], transform=axes[2].transAxes,
                 va="top", ha="left", fontsize=5.4, family="monospace", color=FG)
    axes[2].set_xticks([])
    axes[2].set_yticks([])
    axes[2].set_facecolor("#1a1a1a")
    for spine in axes[2].spines.values():
        spine.set_edgecolor(GRID)
    axes[2].set_title("Result: four prims in the semantic layer,\nmarked guide so they bound but never render", fontsize=7.8)
    fig.suptitle("Safety geometry is derived from the measurement, not chosen; change the envelope and every shell moves",
                 fontsize=8.8)
    save(fig, "zone_derivation.png", [rel(P1_ROOT / "docs" / "zone_knobs.yaml"), rel(RUN_ROOT / "usd_files" / "semantics_model_a.usda")],
         {"envelope_units": envelope, "zones": [{"prim": n, "radius_units": v, "derivation": d} for n, v, d in radii],
          "citation": zones["citation"]})


def latency_waterfall() -> None:
    """Where a launch spends its seconds, cold against cache warm."""
    data = load_sidecar("render_latency_waterfall")
    rows = data["waterfall"]
    lanes, seen = [], set()
    for r in rows:
        key = (r["stage"], r["kind"])
        if key not in seen:
            seen.add(key)
            lanes.append(key)
    lanes.sort(key=lambda k: (k[0], k[1]))
    order = ["container_ready", "kit_initialized", "stage_opened", "lights_ready",
             "first_render_begins", "renderer_completes", "annotators_complete", "file_write_completes"]
    cmap = plt.get_cmap(knob("DECK_WATERFALL_CMAP", "YlGn"))
    colors = {m: cmap(0.25 + 0.7 * n / max(len(order) - 1, 1)) for n, m in enumerate(order)}

    fig, ax = plt.subplots(figsize=(9.3, 2.9))
    numbers = []
    for n, (stage, kind) in enumerate(lanes):
        lane = {r["milestone"]: r for r in rows if r["stage"] == stage and r["kind"] == kind}
        left = 0.0
        for m in order:
            if m not in lane:
                continue
            d = lane[m]["delta_s"]
            ax.barh(n, d, left=left, color=colors[m], edgecolor=BG, linewidth=0.4, height=0.62)
            left += d
        total = lane[order[-1]]["elapsed_s"] if order[-1] in lane else left
        ax.text(total + 6, n, f"{total:.0f}s total", va="center", fontsize=7.6, color=FG)
        numbers.append({"stage": stage, "kind": kind, "total_s": total,
                        "milestones": {m: lane[m]["delta_s"] for m in order if m in lane}})
    ax.set_yticks(range(len(lanes)))
    ax.set_yticklabels([f"{s}\n{k.replace('_', ' ')}" for s, k in lanes], fontsize=7.4)
    ax.set_xlabel("seconds since the Slurm step was submitted")
    ax.set_xlim(0, max(r["total_s"] for r in numbers) * 1.22)
    ax.grid(axis="x", alpha=0.25, linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(handles=[Patch(facecolor=colors[m], label=m.replace("_", " ")) for m in order],
              ncol=4, fontsize=6.6, loc="lower right", labelcolor=FG, framealpha=0.9)
    ax.set_title("Launch latency: the shader and asset cache is the whole cold cost", pad=6)
    save(fig, "latency_waterfall_dark.png", [rel(FIG_DIR / "render_latency_waterfall.png.sidecar.json")],
         {"lanes": numbers, "persistent_stats": data["persistent_stats"]})


def quality_cost() -> None:
    """Renderer cost and image quality against samples per pixel, on one device."""
    data = load_sidecar("persistent_render_sweep")
    stats = sorted(data["stats"], key=lambda r: r["spp"])
    pareto = {r["spp"]: r for r in data["pareto"]}
    spp = [r["spp"] for r in stats]
    secs = [r["median_s"] for r in stats]
    device = stats[0]["device_name"]
    # the top spp is the reference the others are scored against, so its own PSNR is infinite
    scored = [r for r in stats if np.isfinite(pareto[r["spp"]]["psnr_db"])]
    q_secs = [r["median_s"] for r in scored]
    q_joules = [r["joules_per_frame"] for r in scored]
    q_spp = [r["spp"] for r in scored]
    psnr = [pareto[r["spp"]]["psnr_db"] for r in scored]
    print(f"build_figures: sweep {len(stats)} points, {len(scored)} scored against the {max(spp)} spp reference", flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(9.3, 2.75), layout="constrained")
    axes[0].plot(spp, secs, marker="o", color=ACCENT, linewidth=1.8, markersize=5)
    for x, y in zip(spp, secs):
        axes[0].annotate(f"{y:.2f}s", (x, y), textcoords="offset points", xytext=(-11, 4), fontsize=6.8, color=FG)
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("samples per pixel")
    axes[0].set_ylabel("seconds per frame")
    axes[0].set_title("Renderer cost", pad=4)

    axes[1].plot(q_secs, psnr, marker="o", color=ACCENT, linewidth=1.8, markersize=5)
    for x, y, s in zip(q_secs, psnr, q_spp):
        axes[1].annotate(f"{s} spp", (x, y), textcoords="offset points", xytext=(4, -9), fontsize=6.8, color=FG)
    floor = float(knob("DECK_PSNR_FLOOR_DB", "30"))
    axes[1].axhline(floor, color=WARN, linestyle=":", linewidth=1.2)
    axes[1].annotate(f"convergence floor {floor:.0f} dB", (q_secs[0], floor), textcoords="offset points",
                     xytext=(2, 5), fontsize=6.6, color=WARN)
    axes[1].set_xlabel("seconds per frame")
    axes[1].set_ylabel(f"PSNR vs {max(spp)} spp reference (dB)")
    axes[1].set_title("Quality against time", pad=4)

    axes[2].plot(q_joules, psnr, marker="o", color=ACCENT, linewidth=1.8, markersize=5)
    for x, y, s in zip(q_joules, psnr, q_spp):
        axes[2].annotate(f"{s} spp", (x, y), textcoords="offset points", xytext=(4, -9), fontsize=6.8, color=FG)
    axes[2].set_xlabel("joules per frame (NVML counter)")
    axes[2].set_ylabel("PSNR (dB)")
    axes[2].set_title("Quality against energy", pad=4)

    for ax in axes:
        ax.grid(alpha=0.22, linewidth=0.5)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.suptitle(f"Isolated spp sweep at 1920x1080 on {device}", fontsize=9)
    save(fig, "quality_vs_cost_dark.png", [rel(FIG_DIR / "persistent_render_sweep.png.sidecar.json")],
         {"points": [{"spp": r["spp"], "median_s": r["median_s"], "joules_per_frame": r["joules_per_frame"],
                      "psnr_db": pareto[r["spp"]]["psnr_db"], "peak_gpu_mem_mb": r["peak_gpu_mem_mb"],
                      "median_power_w": r["median_power_w"], "frames": r["frames"]} for r in stats],
          "device_name": device, "psnr_floor_db": floor, "psnr_reference_spp": max(spp)})


def scale_residuals() -> None:
    """Landmark residuals at the best-fit scale, plus which axes the population can identify."""
    data = load_sidecar("scale_residuals")
    marks = data["landmarks"]
    best = data["best_fit_mpu"]
    marks = sorted(marks, key=lambda r: r["residual_at_best_fit"])
    tol = float(knob("DECK_SCALE_TOL_FRAC", "0.05")) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.5), gridspec_kw={"width_ratios": [3.1, 1]}, layout="constrained")
    ax = axes[0]
    ys = range(len(marks))
    vals = [r["residual_at_best_fit"] * 100 for r in marks]
    cols = [ACCENT if r["admissible_for_scale"] else WARN for r in marks]
    ax.barh(list(ys), vals, color=cols, height=0.68)
    ax.axvspan(-tol, tol, color=ACCENT, alpha=0.09, zorder=0)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([f"{r['landmark']} [{r['role']}]" for r in marks], fontsize=6.5)
    ax.set_xlabel(f"residual at best-fit metersPerUnit {best:.4f} (percent)")
    ax.axvline(0, color=GRID, linewidth=0.8)
    ax.set_title(f"Landmark residuals, band is the {tol:.0f} percent tolerance", pad=6, fontsize=8.6)
    ax.grid(axis="x", alpha=0.22, linewidth=0.5)
    ax.set_axisbelow(True)

    ax2 = axes[1]
    axinfo = data["axes"]
    ax2.bar([a["axis"] for a in axinfo], [a["mpu"] for a in axinfo],
            color=[ACCENT if a["identifiable"] else WARN for a in axinfo], width=0.6)
    ax2.axhline(best, color=FG, linestyle="--", linewidth=1.0)
    for n, a in enumerate(axinfo):
        ax2.text(n, a["mpu"] + 0.03, f"{a['leverage_share'] * 100:.1f}%", ha="center", fontsize=7.2, color=FG)
    ax2.set_ylim(0, max(a["mpu"] for a in axinfo) * 1.3)
    ax2.set_ylabel("metersPerUnit")
    ax2.set_xlabel(f"leverage share, dashed is uniform {best:.3f}", fontsize=7.2)
    ax2.set_title("Per-axis fit", pad=6, fontsize=8.6)
    ax2.grid(axis="y", alpha=0.22, linewidth=0.5)
    ax2.set_axisbelow(True)
    for a in (ax, ax2):
        for spine in ("top", "right"):
            a.spines[spine].set_visible(False)
    save(fig, "scale_residuals_dark.png", [rel(FIG_DIR / "scale_residuals.png.sidecar.json")],
         {"best_fit_mpu": best, "landmarks": marks, "axes": axinfo, "tolerance_percent": tol})


def exposure_gap() -> None:
    """The two views whose image-quality gates fail, each captioned with the check that actually failed."""
    plates_src = CAP_DIR / "material_plates" / "rgb_f000.png"
    safety_src = CAP_DIR / "annotated_view" / "rgb_f000.png"
    gates = load_sidecar("material_plates")
    launches = load_sidecar("render_baseline_frames")["launches"]
    plates_gates, safety_gates = gates["plates"]["gates"], gates["annotated"]
    failing = {"material_plates": [k for k, ok in plates_gates["checks"].items() if not ok],
               "safety_zone": [k for k, ok in safety_gates["checks"].items() if not ok]}
    print(f"build_figures: failing gates {failing}", flush=True)

    plates = plt.imread(plates_src)[:, :, :3].astype(np.float32)
    safety = plt.imread(safety_src)[:, :, :3].astype(np.float32)
    safety_boost = np.clip(safety ** (1.0 / GAMMA_BOOST), 0, 1)

    def verdict(failed: list[str]) -> str:
        return "passes every check" if not failed else "fails " + ", ".join(failed)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.6))
    axes[0].imshow(np.clip(plates, 0, 1))
    axes[0].set_title(
        f"Material plates: median luminance {plates_gates['lum_p50']:.0f} over a floor of "
        f"{plates_gates['thresholds']['lum_p50_min']:.0f}, edge density {plates_gates['edge_density']:.4f} over "
        f"{plates_gates['thresholds']['edge_density_min']:.2f}\n{verdict(failing['material_plates'])}",
        pad=4, fontsize=8.0)
    axes[1].imshow(safety_boost)
    axes[1].set_title(
        f"Safety-zone view, gamma {GAMMA_BOOST:.1f} applied for print only\nmedian luminance "
        f"{safety_gates['lum_p50']:.0f} over a floor of {safety_gates['thresholds']['lum_p50_min']:.0f}, "
        f"{verdict(failing['safety_zone'])}", pad=4, fontsize=8.0)
    for ax in axes:
        ax.axis("off")
    ok = not failing["material_plates"] and not failing["safety_zone"]
    fig.suptitle("The two views the display gates are hardest on, and what each one measured"
                 + (": both pass under the measured lighting" if ok else ""), fontsize=8.8, y=1.04)
    save(fig, "exposure_gap_dark.png",
         [rel(plates_src), rel(safety_src), rel(FIG_DIR / "material_plates.png.sidecar.json")],
         {"failing_checks": failing,
          "material_plates_gates": plates_gates,
          "safety_view_gates": safety_gates,
          "gamma_boost": GAMMA_BOOST,
          "baseline_launch_gates": [{"stage": r["stage"], "kind": r["kind"],
                                     "subject_lum_p50": r["subject_lum_p50"], "gates_ok": r["gates_ok"]}
                                    for r in launches]})


def current_pair() -> None:
    """The delivered asset beside everything this phase authored, from one camera under this run's measured light."""
    pair_root = Path(knob("DECK_CURRENT_PAIR_DIR", str(P1_ROOT / "assets" / "deck" / f"paired_render_{RUN_ID}")))
    frames_dir = pair_root / "out"
    sidecar = pair_root / "paired_render.sidecar.json"
    if not (frames_dir / "material_pair_textured" / "rgb_f000.npy").exists() or not sidecar.exists():
        print(f"build_figures: the current pair is not rendered yet ({pair_root} holds no frames), so "
              f"current_pair_dark.png is skipped; run assets/deck/render_current_pair.sh to produce it", flush=True)
        return

    side = json.loads(sidecar.read_text())
    m = side["metrics"]
    # The PNG is the display image the capture tonemapped and exposed; the npy beside it is the linear buffer, which
    # under this run's measured exposure reads near white and needs no print lift at all.
    frames = {key: plt.imread(frames_dir / f"material_pair_{key}" / "rgb_f000.png")[:, :, :3].astype(np.float32)
              for key in ("untextured", "textured")}
    seg = np.load(frames_dir / "material_pair_textured" / "instance_id_segmentation_f000.npy")
    box = content_box(seg != 0, float(knob("DECK_PAIR_PAD_FRAC", "0.012")))
    h, w = box[0].stop - box[0].start, box[1].stop - box[1].start
    print(f"build_figures: current pair subject {m['subject_frac_of_frame'] * 100:.1f} percent of frame, "
          f"ssim {m['subject_ssim']:.4f}, mean abs diff {m['subject_mean_abs_diff']:.1f} of 255", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(9.3, 9.3 / 2 * h / w + 0.85))
    captions = [
        ("Delivered: NASA-derived geometry as it ships", "47 materials, no image bound to any of them"),
        ("Authored: every layer this phase built, composed",
         "8 record-required maps by recorded role, recorded roughness\nand specular, bump chains as derived tangent normals"),
    ]
    for ax, key, (title, sub) in zip(axes, ("untextured", "textured"), captions):
        ax.imshow(np.clip(frames[key][box], 0, 1))
        ax.set_title(f"{title}\n{sub}", pad=5, fontsize=8.4)
        ax.axis("off")
    # What lit the frame, read from the frame's own record rather than assumed: the optics sit in the shield's shadow
    # at every real epoch, so a view that shows them is lit by a Sun this figure re-aimed and is not epoch radiometry.
    frame_side = json.loads((frames_dir / "material_pair_textured" / "frames_sidecar.json").read_text())
    sun = frame_side["environment"]["sun"]
    epoch_sun = json.loads((REP_DIR / "results.json").read_text()).get("lighting", {}).get("sun_dir")
    reaimed = epoch_sun is None or any(abs(a - b) > 1e-3 for a, b in zip(sun["direction_to_source"], epoch_sun))
    lighting = ("the Sun re-aimed onto the optics at its measured intensity, because at every real epoch they sit in "
                "the shield's shadow" if reaimed else "this run's measured epoch illumination")
    fig.suptitle(f"Same stage, camera and {side['render']['spp']} samples per pixel: only the authored appearance "
                 f"differs. Structural similarity over the spacecraft {m['subject_ssim']:.3f},\nmean absolute difference "
                 f"{m['subject_mean_abs_diff']:.1f} of 255. Lit by {lighting}.", fontsize=8.6, y=1.0)
    save(fig, "current_pair_dark.png",
         [rel(sidecar)] + [rel(frames_dir / f"material_pair_{k}" / "rgb_f000.npy") for k in frames],
         {"run_id": RUN_ID, "metrics": m, "render": side["render"], "stages": side["stages"],
          "crop_box_x0y0x1y1": [box[1].start, box[0].start, box[1].stop, box[0].stop]})


def physics_dynamics() -> None:
    """What PhysX reproduced, what drifted when nothing was applied, and which collider level was chosen."""
    report = json.loads((REP_DIR / "physics_dynamics.json").read_text())
    closed = report["closed_form"]
    conservation = report["conservation"]
    levels = [row for row in report["levels_of_detail"] if not row.get("error") and not row.get("duplicate_of")]
    selected = report["selected"]

    fig, axes = plt.subplots(1, 3, figsize=(9.3, 3.3), gridspec_kw={"width_ratios": [1.35, 1, 1.1]}, layout="constrained")

    # Closed forms: the relative error of each prediction against the bar it is held to.
    def quantity(name: str) -> str:
        for unit in ("_m_s", "_rad_s", "_m", "_rad"):
            if name.endswith(unit):
                return name[: -len(unit)].replace("_", " ")
        return name.replace("_", " ")

    labels = [f"{row['experiment'].replace('_', ' ')}: {quantity(row['quantity'])}" for row in closed]
    errors = [max(row["relative_error"], 1e-8) for row in closed]
    y = np.arange(len(closed))
    axes[0].barh(y, errors, color=ACCENT, height=0.68)
    axes[0].set_yticks(y, labels, fontsize=7.2)
    axes[0].invert_yaxis()
    axes[0].set_xscale("log")
    for index, bar in enumerate(sorted({row["tolerance"] for row in closed})):
        axes[0].axvline(bar, color=WARN, linestyle="--", linewidth=1.0)
        axes[0].annotate(f"{bar:.0%} bar", (bar, 0.6 + index * 1.5), color=WARN, fontsize=7.0,
                         ha="right", va="center", rotation=90)
    axes[0].set_xlabel("relative error against the closed form")
    axes[0].set_title(f"Applied force and torque: {len(closed)} predictions,\nworst {max(errors):.1e} against a "
                      f"{min(row['tolerance'] for row in closed):.0%} bar", fontsize=8.4)
    axes[0].grid(axis="x", alpha=0.35)

    # Conservation: what moved across the unforced window, with zero shown as the floor it is.
    names = [row["quantity"] for row in conservation]
    drifts = [row["drift"] for row in conservation]
    floor = min([d for d in drifts if d > 0] or [1e-6]) / 12.0
    axes[1].barh(np.arange(len(names)), [d if d > 0 else floor for d in drifts],
                 color=[ACCENT if d > 0 else GRID for d in drifts], height=0.62)
    axes[1].set_yticks(np.arange(len(names)), [n.replace(" ", "\n", 1) for n in names], fontsize=7.2)
    axes[1].invert_yaxis()
    axes[1].set_xscale("log")
    for index, drift in enumerate(drifts):
        axes[1].annotate("0, exactly" if drift == 0 else f"{drift:.1e}",
                         (drift if drift > 0 else floor, index), xytext=(4, 0), textcoords="offset points",
                         va="center", fontsize=7.2, color=FG)
    axes[1].set_xlabel("relative drift over the unforced window")
    axes[1].set_title("Nothing applied, 240 steps:\nwhat the solver let go of", fontsize=8.4)
    axes[1].grid(axis="x", alpha=0.35)

    # Collider levels: fidelity against the cost of stepping them.
    # Labels are staggered and the error axis is logarithmic, because most of the levels sit in one cluster.
    for index, row in enumerate(sorted(levels, key=lambda r: r["distance_p50_m"])):
        chosen = row["lod"] == selected
        axes[2].scatter(row["step_cost_ms"], row["distance_p50_m"], s=80 if chosen else 40,
                        color=ACCENT if chosen else FG, marker="*" if chosen else "o",
                        zorder=3 if chosen else 2, edgecolor=BG, linewidth=0.6)
        axes[2].annotate(row["lod"] + (", authored and selected" if chosen else ""),
                         (row["step_cost_ms"], row["distance_p50_m"]),
                         xytext=(6, 6 if index % 2 == 0 else -11), textcoords="offset points",
                         ha="left", fontsize=6.8, color=ACCENT if chosen else FG)
    axes[2].set_yscale("log")
    axes[2].set_xlabel("cost of one physics step (ms)")
    axes[2].set_ylabel("median hit-distance error (m, log)")
    axes[2].set_title(f"Collider levels of detail:\n{report['rays']['reference_hits']:,} reference rays, "
                      f"{len(levels)} levels", fontsize=8.4)
    axes[2].grid(alpha=0.35)
    axes[2].margins(x=0.34, y=0.34)

    fig.suptitle("Physics reconstruction: the mass moves as authored, the solver holds it, and the collider level is chosen",
                 fontsize=8.8)
    save(fig, "physics_dynamics_dark.png", [rel(REP_DIR / "physics_dynamics.json")],
         {"closed_form": [{"experiment": r["experiment"], "quantity": r["quantity"],
                           "relative_error": r["relative_error"], "tolerance": r["tolerance"]} for r in closed],
          "conservation": conservation,
          "levels_of_detail": [{"lod": r["lod"], "step_cost_ms": r["step_cost_ms"],
                                "distance_p50_m": r["distance_p50_m"], "hit_agreement": r["hit_agreement"]}
                               for r in levels],
          "selected": selected, "rays": report["rays"], "state": report["state"]})


def main() -> int:
    t0 = time.time()
    assert RUN_ROOT.is_dir(), f"missing run root {RUN_ROOT}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"build_figures: run {RUN_ID} root {RUN_ROOT}", flush=True)
    print(f"build_figures: writing to {OUT_DIR} at dpi {DPI} on background {BG} accent {ACCENT}", flush=True)

    steps = [
        ("hero render", hero_render),
        ("material pair", material_pair),
        ("conversion proof", conversion_proof),
        ("map atlas", map_atlas),
        ("identity resolution", identity_resolution),
        ("class coverage", class_coverage),
        ("landmark measurement", landmark_measurement),
        ("zone derivation", zone_derivation),
        ("class views", class_views_3up),
        ("annotator stack", annotator_stack),
        ("latency waterfall", latency_waterfall),
        ("quality against cost", quality_cost),
        ("scale residuals", scale_residuals),
        ("exposure gap", exposure_gap),
        ("current pair", current_pair),
        ("physics dynamics", physics_dynamics),
    ]
    for name, fn in steps:
        t = time.time()
        print(f"build_figures: start {name}", flush=True)
        fn()
        print(f"build_figures: done {name} in {time.time() - t:.1f}s", flush=True)

    total = sum(r["bytes"] for r in WRITTEN)
    print(f"build_figures: {len(WRITTEN)} figures, {total} bytes total, elapsed {time.time() - t0:.1f}s", flush=True)
    for r in WRITTEN:
        print(f"build_figures:   {r['figure']:32s} {r['bytes']:>9d} bytes sha {r['sha256']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
