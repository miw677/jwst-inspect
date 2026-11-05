"""Render regression checks for the golden set (G1-18): structural similarity, mean absolute pixel difference and embedding distance against a golden view, thresholds derived from the measured floor, and the buffer, label and change-region checks.

Every array function takes the array module (NumPy or CuPy) and, where it blurs, the matching Gaussian filter, so the same code runs on the granted device and on the host cross-check.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

THRESHOLDS_SCHEMA = "render_regression_thresholds_v1"
THRESHOLDS_SCHEMA_VIEW = "render_regression_thresholds_v2"
LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)
METRICS = ("ssim", "mapd", "tile_mad", "embedding_rmse")
Filter = Callable[..., Any]


def flatten(rgba: Any, *, xp: Any = np) -> Any:
    """Premultiply alpha onto black and return rgb in [0, 1] as float32, rounding to the eight-bit level the host flatten keeps."""
    array = xp.asarray(rgba)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(f"expected HxWx3 or HxWx4, got shape {array.shape}")
    rgb = array[..., :3].astype(xp.float32)
    if array.shape[2] == 4:
        rgb = xp.clip(xp.rint(rgb * (array[..., 3:4].astype(xp.float32) / 255.0)), 0, 255)
    return rgb / 255.0


def luma(rgba: Any, *, xp: Any = np) -> Any:
    """Rec. 709 luma in [0, 1] from an eight-bit rgb or rgba frame."""
    rgb = flatten(rgba, xp=xp)
    return rgb[..., 0] * LUMA_WEIGHTS[0] + rgb[..., 1] * LUMA_WEIGHTS[1] + rgb[..., 2] * LUMA_WEIGHTS[2]


def ssim(la: Any, lb: Any, *, gaussian: Filter, sigma: float = 1.5, truncate: float = 3.5, k1: float = 0.01, k2: float = 0.03) -> float:
    """Mean structural similarity of two luma frames with the Gaussian window of the host implementation."""
    if la.shape != lb.shape:
        raise ValueError(f"frames differ in shape: {la.shape} against {lb.shape}")

    def blur(x: Any) -> Any:
        return gaussian(x, sigma=sigma, truncate=truncate, mode="reflect")

    c1, c2 = k1**2, k2**2
    mu_a, mu_b = blur(la), blur(lb)
    var_a = blur(la * la) - mu_a * mu_a
    var_b = blur(lb * lb) - mu_b * mu_b
    cov = blur(la * lb) - mu_a * mu_b
    return float((((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) / ((mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2))).mean())


def mapd(rgba_a: Any, rgba_b: Any, *, xp: Any = np) -> float:
    """Mean absolute pixel difference over the three colour channels, in [0, 1]."""
    a, b = flatten(rgba_a, xp=xp), flatten(rgba_b, xp=xp)
    if a.shape != b.shape:
        raise ValueError(f"frames differ in shape: {a.shape} against {b.shape}")
    return float(xp.abs(a - b).mean())


def _tile_grid(values: Any, tile: int, reduce: str) -> Any:
    """Square tiles of the given side over a 2-D array, cropped to whole tiles, reduced by mean or any."""
    if tile < 1:
        raise ValueError(f"tile must be a positive pixel count, got {tile}")
    h, w = values.shape
    cropped = values[: h - h % tile, : w - w % tile]
    if cropped.size == 0:
        raise ValueError(f"tile {tile} is larger than the frame {values.shape}")
    blocks = cropped.reshape(h // tile, tile, w // tile, tile)
    return blocks.mean(axis=(1, 3)) if reduce == "mean" else blocks.any(axis=(1, 3))


def worst_tile_mad(la: Any, lb: Any, *, tile: int, xp: Any = np) -> float:
    """The largest mean absolute luma difference over square tiles of the given side, so a change confined to a small region is not averaged away by the whole frame."""
    if la.shape != lb.shape:
        raise ValueError(f"frames differ in shape: {la.shape} against {lb.shape}")
    return float(_tile_grid(xp.abs(la - lb), tile, "mean").max())


def tile_localization(delta: Any, mask: Any, *, tile: int, ceiling: float, xp: Any = np) -> dict[str, Any]:
    """The tiles whose mean absolute luma change crosses the worst-tile ceiling, and their concentration in the tiles the annotated region touches."""
    hot = _tile_grid(xp.abs(delta), tile, "mean") > ceiling
    region = _tile_grid(mask, tile, "any")
    hot_tiles, hot_inside, region_share = int(hot.sum()), int((hot & region).sum()), float(region.mean())
    enrichment = (hot_inside / hot_tiles) / region_share if hot_tiles and region_share > 0.0 else 0.0
    return {"hot_tiles": hot_tiles, "hot_tiles_inside": hot_inside, "region_tile_share": region_share, "tile_enrichment": enrichment}


def depletion(inside_share: float, region_share: float) -> float:
    """How far the changed share outside a region falls below the frame's share outside it; enrichment cannot exceed one over the region's share, so a region filling most of the frame is judged by this instead."""
    outside = 1.0 - inside_share
    return (1.0 - region_share) / outside if outside > 0.0 else float("inf")


def judged_localization(located: Mapping[str, Any], tiles: Mapping[str, Any], *, tile: int, detect_ratio: float) -> dict[str, Any]:
    """Localization by changed pixels when they number at least one tile, otherwise by breaching tiles, the resolution the worst-tile metric flags at.

    A change judged by its pixels needs a region that can hold one tile of them to be in frame; a sub-tile change is
    judged by its breaching tiles, where a region touching one tile is in frame. Either enrichment or outside depletion
    reaching the detection ratio localizes the change.
    """
    resolution = "pixel" if located["changed_pixels"] >= tile * tile else "tile"
    if resolution == "pixel":
        enrichment, depleted = located["enrichment"], depletion(located["inside_share"], located["region_share"])
        visible = located["region_pixels"] >= tile * tile
    else:
        hot_share = tiles["hot_tiles_inside"] / tiles["hot_tiles"] if tiles["hot_tiles"] else 0.0
        enrichment, depleted = tiles["tile_enrichment"], depletion(hot_share, tiles["region_tile_share"])
        visible = tiles["region_tile_share"] > 0.0
    return {"resolution": resolution, "judged_enrichment": enrichment, "judged_depletion": depleted, "region_visible": bool(visible), "localized": bool(visible and (enrichment >= detect_ratio or depleted >= detect_ratio))}


def embedding_rmse(e_a: Any, e_b: Any, *, xp: Any = np) -> float:
    """Root mean square difference between two embedding vectors of the same length."""
    a, b = xp.asarray(e_a, dtype=xp.float64).ravel(), xp.asarray(e_b, dtype=xp.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"embeddings differ in length: {a.shape} against {b.shape}")
    return float(xp.sqrt(((a - b) ** 2).mean()))


def _limits(floors: Mapping[str, float], detect_ratio: float) -> dict[str, float]:
    return {
        "ssim_floor": 1.0 - detect_ratio * floors["ssim"],
        "mapd_ceiling": detect_ratio * floors["mapd"],
        "tile_mad_ceiling": detect_ratio * floors["tile_mad"],
        "embedding_rmse_ceiling": detect_ratio * floors["embedding_rmse"],
    }


def thresholds_from_floor(floor_rows: Iterable[Mapping[str, Any]], *, detect_ratio: float, basis: str, scope: str = "worst") -> dict[str, Any]:
    """Thresholds at the detection ratio over the noise comparison, from the worst view for every view or, at view scope, from each view's own floor held at or above the median view's."""
    if scope not in ("worst", "view"):
        raise ValueError(f"threshold scope {scope!r} is neither 'worst' nor 'view'")
    rows = list(floor_rows)
    if not rows:
        raise ValueError("no noise comparison rows to derive thresholds from")
    worst_dissimilarity = max(rows, key=lambda r: 1.0 - r["ssim"])
    worst_mapd = max(rows, key=lambda r: r["mapd"])
    worst_tile = max(rows, key=lambda r: r["tile_mad"])
    worst_embedding = max(rows, key=lambda r: r["embedding_rmse"])
    floors = {"ssim": 1.0 - worst_dissimilarity["ssim"], "mapd": worst_mapd["mapd"], "tile_mad": worst_tile["tile_mad"], "embedding_rmse": worst_embedding["embedding_rmse"]}
    zero = [name for name, value in floors.items() if value <= 0.0]
    if zero:
        raise ValueError(f"the noise comparison is identical on {zero}; a zero floor cannot set a threshold, render a convergence anchor")
    record = {
        "schema": THRESHOLDS_SCHEMA,
        "basis": basis,
        "scope": scope,
        "detect_ratio": float(detect_ratio),
        "views": len(rows),
        "floors": floors,
        "worst_views": {"ssim": worst_dissimilarity["view"], "mapd": worst_mapd["view"], "tile_mad": worst_tile["view"], "embedding_rmse": worst_embedding["view"]},
        **_limits(floors, detect_ratio),
    }
    if scope == "view":
        view_floors = [{"ssim": 1.0 - r["ssim"], "mapd": r["mapd"], "tile_mad": r["tile_mad"], "embedding_rmse": r["embedding_rmse"]} for r in rows]
        # one repeat pair per view can sit unusually close; the median view's floor keeps a quiet view from a hair trigger
        medians = {name: float(np.median([f[name] for f in view_floors])) for name in floors}
        if any(value <= 0.0 for value in medians.values()):
            raise ValueError(f"the median view floor is zero on {[k for k, v in medians.items() if v <= 0.0]}; per-view thresholds need a noise floor on most views")
        record["schema"] = THRESHOLDS_SCHEMA_VIEW
        record["median_floors"] = medians
        record["per_view"] = {}
        for r, f in zip(rows, view_floors, strict=True):
            held = {name: max(f[name], medians[name]) for name in floors}
            record["per_view"][r["view"]] = {"floors": held, **_limits(held, detect_ratio)}
    return record


def breaches(row: Mapping[str, Any], thresholds: Mapping[str, Any]) -> list[str]:
    """The metrics of one view comparison that cross their threshold, the view's own at view scope."""
    limits = thresholds
    if "per_view" in thresholds:
        if row["view"] not in thresholds["per_view"]:
            raise KeyError(f"view {row['view']!r} has no per-view threshold; the threshold record covers {sorted(thresholds['per_view'])}")
        limits = thresholds["per_view"][row["view"]]
    out = []
    if row["ssim"] < limits["ssim_floor"]:
        out.append("ssim")
    if row["mapd"] > limits["mapd_ceiling"]:
        out.append("mapd")
    if row["tile_mad"] > limits["tile_mad_ceiling"]:
        out.append("tile_mad")
    if row["embedding_rmse"] > limits["embedding_rmse_ceiling"]:
        out.append("embedding_rmse")
    return out


def view_inventory(render_dir: Path, name: str) -> dict[str, Any]:
    """What one rendered view carries on disk without loading it: whether the sidecar exists and which declared buffers have their file."""
    sidecar_path = Path(render_dir) / f"{name}.sidecar.json"
    if not sidecar_path.is_file():
        return {"view": name, "sidecar": False, "present": set()}
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    present = {annotator for annotator, entry in (sidecar.get("buffers") or {}).items() if (Path(render_dir) / entry["path"]).is_file()}
    return {"view": name, "sidecar": True, "present": present}


def missing_buffers(present: Iterable[str], required: Iterable[str], *, sidecar: bool = True) -> list[str]:
    """Required buffers a view lacks, with the sidecar named first when it is absent."""
    missing = sorted(set(required) - set(present))
    return (["sidecar"] if not sidecar else []) + missing


def class_shares(semantic: Any, id_to_labels: Mapping[str, Any], *, xp: Any = np) -> dict[str, float]:
    """Pixel share of every class name in one segmentation, counted on the device with bincount."""
    ids = xp.asarray(semantic).astype(xp.int64).ravel()
    counts = xp.bincount(ids)
    total = float(ids.size)
    shares: dict[str, float] = {}
    for key, value in id_to_labels.items():
        index = int(key)
        if index >= counts.size:
            continue
        name = value.get("class", "") if isinstance(value, Mapping) else str(value)
        count = float(counts[index])
        if count:
            shares[name] = shares.get(name, 0.0) + count / total
    return shares


def share_noise(golden: Mapping[str, float], floors: Iterable[Mapping[str, float]]) -> dict[str, float]:
    """Each class's largest share move against the golden view over the floor comparisons."""
    out: dict[str, float] = {}
    for floor in floors:
        for name in set(floor) | set(golden):
            out[name] = max(out.get(name, 0.0), abs(floor.get(name, 0.0) - golden.get(name, 0.0)))
    return out


def share_drift(candidate: Mapping[str, float], golden: Mapping[str, float], noise: Mapping[str, float], *, detect_ratio: float, noise_move: Mapping[str, float] | None = None) -> list[dict[str, Any]]:
    """Classes whose pixel share moved against the golden view by the detection ratio over the larger of the noise comparison's move and the recorded noise move; with no noise move, any move counts."""
    out = []
    for name in sorted(set(candidate) | set(golden)):
        change = abs(candidate.get(name, 0.0) - golden.get(name, 0.0))
        floor = max(abs(noise.get(name, 0.0) - golden.get(name, 0.0)), (noise_move or {}).get(name, 0.0))
        if change > (detect_ratio * floor if floor > 0.0 else 0.0):
            out.append({"class": name, "golden_share": golden.get(name, 0.0), "candidate_share": candidate.get(name, 0.0), "noise_move": floor})
    return out


def change_mask(delta_luma: Any, noise_luma: Any, *, detect_ratio: float, quantum: float, gaussian: Filter, sigma: float, xp: Any = np) -> Any:
    """Pixels whose luma moves by the detection ratio over the smoothed local noise, never below one quantum."""
    local = xp.maximum(gaussian(xp.abs(noise_luma), sigma=sigma, mode="reflect"), quantum)
    return xp.abs(delta_luma) > detect_ratio * local


def change_region(delta_luma: Any, noise_luma: Any, region: Any, *, detect_ratio: float, quantum: float, gaussian: Filter, sigma: float, xp: Any = np) -> dict[str, float]:
    """Where a change lands: a pixel changed when its luma moves by the detection ratio over the smoothed local noise (never below one quantum); enrichment is the changed share inside the region over the region's share of the frame."""
    changed = change_mask(delta_luma, noise_luma, detect_ratio=detect_ratio, quantum=quantum, gaussian=gaussian, sigma=sigma, xp=xp)
    region = xp.asarray(region, dtype=bool)
    changed_count = float(changed.sum())
    region_share = float(region.mean())
    inside = float((changed & region).sum())
    inside_share = inside / changed_count if changed_count else 0.0
    return {
        "changed_pixels": changed_count,
        "changed_inside": inside,
        "inside_share": inside_share,
        "region_share": region_share,
        "region_pixels": float(region.sum()),
        "enrichment": inside_share / region_share if region_share else 0.0,
    }


def class_mask(semantic: Any, id_to_labels: Mapping[str, Any], classes: Iterable[str], *, xp: Any = np) -> Any:
    """Boolean mask of the pixels whose class name is in the given set."""
    wanted = set(classes)
    ids = [int(k) for k, v in id_to_labels.items() if (v.get("class", "") if isinstance(v, Mapping) else str(v)) in wanted]
    seg = xp.asarray(semantic).astype(xp.int64)
    if not ids:
        return xp.zeros(seg.shape, dtype=bool)
    return xp.isin(seg, xp.asarray(ids, dtype=xp.int64))


def prim_mask(instance: Any, id_to_labels: Mapping[str, Any], prefixes: Iterable[str], *, xp: Any = np) -> Any:
    """Boolean mask of the pixels whose instance prim path lies under any of the given prim paths."""
    roots = [p.rstrip("/") for p in prefixes]
    ids = [int(k) for k, v in id_to_labels.items() if isinstance(v, str) and any(v == r or v.startswith(r + "/") for r in roots)]
    seg = xp.asarray(instance).astype(xp.int64)
    if not ids:
        return xp.zeros(seg.shape, dtype=bool)
    return xp.isin(seg, xp.asarray(ids, dtype=xp.int64))


def outside_classes(changed: Any, region: Any, semantic: Any, id_to_labels: Mapping[str, Any], *, top: int = 3, xp: Any = np) -> list[dict[str, Any]]:
    """Classes of the changed pixels that fall outside the region, largest first."""
    outside = xp.asarray(changed, dtype=bool) & ~xp.asarray(region, dtype=bool)
    ids = xp.asarray(semantic).astype(xp.int64)[outside]
    if not int(ids.size):
        return []
    counts = xp.bincount(ids)
    names = _names(id_to_labels, "class")
    rows: dict[str, int] = {}
    for index in [int(i) for i in xp.nonzero(counts)[0].tolist()]:
        name = names.get(index, "unlabelled")
        rows[name] = rows.get(name, 0) + int(counts[index])
    return [{"class": name, "pixels": count} for name, count in sorted(rows.items(), key=lambda kv: (-kv[1], kv[0]))[:top]]


def _names(id_to_labels: Mapping[str, Any], kind: str) -> dict[int, str]:
    """Segmentation id to class name, or to prim path for an instance map; ids with no class or no prim path are left out."""
    out: dict[int, str] = {}
    for key, value in id_to_labels.items():
        if kind == "class":
            name = value.get("class", "") if isinstance(value, Mapping) else str(value)
        else:
            name = value if isinstance(value, str) and value.startswith("/") else ""
        if name:
            out[int(key)] = name
    return out


def _coded(segmentation: Any, names: Mapping[int, str], index: Mapping[str, int], *, xp: Any) -> Any:
    """Per-pixel code of each id's name in a shared index, so two frames with different id numbering compare by name; unnamed ids read -1."""
    seg = xp.asarray(segmentation).astype(xp.int64)
    seg_max = int(seg.max()) if int(seg.size) else 0
    table = np.full(max([seg_max, *names]) + 1, -1, dtype=np.int64)
    for key, name in names.items():
        table[key] = index[name]
    return xp.asarray(table)[seg]


def relabelled_pixels(golden: Mapping[str, Any], candidate: Mapping[str, Any], *, xp: Any = np) -> dict[str, Any]:
    """Pixels whose instance prim is the same in both frames while its class differs: a relabel, which geometry moving an instance never produces."""
    prims_g, prims_c = _names(golden["instance_labels"], "prim"), _names(candidate["instance_labels"], "prim")
    classes_g, classes_c = _names(golden["semantic_labels"], "class"), _names(candidate["semantic_labels"], "class")
    prim_index = {name: i for i, name in enumerate(sorted(set(prims_g.values()) | set(prims_c.values())))}
    class_names = sorted(set(classes_g.values()) | set(classes_c.values()))
    class_index = {name: i for i, name in enumerate(class_names)}
    pg, pc = _coded(golden["instance"], prims_g, prim_index, xp=xp), _coded(candidate["instance"], prims_c, prim_index, xp=xp)
    cg, cc = _coded(golden["semantic"], classes_g, class_index, xp=xp), _coded(candidate["semantic"], classes_c, class_index, xp=xp)
    same = (pg >= 0) & (pg == pc)
    relabel = same & (cg != cc)
    count = int(relabel.sum())
    transitions: dict[str, int] = {}
    if count:
        width = len(class_names) + 1
        pairs = xp.bincount(((cg[relabel] + 1) * width + (cc[relabel] + 1)).ravel(), minlength=width * width)
        label = ["unlabelled", *class_names]
        for code in [int(i) for i in xp.nonzero(pairs)[0].tolist()]:
            transitions[f"{label[code // width]}>{label[code % width]}"] = int(pairs[code])
    return {"relabelled_pixels": count, "same_prim_pixels": int(same.sum()), "relabel_share": count / float(pg.size), "transitions": transitions}


def _swaps(golden: Mapping[str, Any], candidate: Mapping[str, Any], tie_depth_m: float | None, *, xp: Any) -> tuple[Any, Any, Any, Any, list[str]]:
    """Pixels whose instance prim differs, the subset that are ties between coincident surfaces, and the prim codes and names behind them."""
    prims_g, prims_c = _names(golden["instance_labels"], "prim"), _names(candidate["instance_labels"], "prim")
    prim_names = sorted(set(prims_g.values()) | set(prims_c.values()))
    prim_index = {name: i for i, name in enumerate(prim_names)}
    pg, pc = _coded(golden["instance"], prims_g, prim_index, xp=xp), _coded(candidate["instance"], prims_c, prim_index, xp=xp)
    swapped = pg != pc
    ties = xp.zeros(swapped.shape, dtype=bool)
    if tie_depth_m is not None:
        if "distance" not in golden or "distance" not in candidate:
            raise ValueError("a tie depth was given but a frame carries no distance buffer; load distance_to_camera with the segmentation")
        classes_g, classes_c = _names(golden["semantic_labels"], "class"), _names(candidate["semantic_labels"], "class")
        class_index = {name: i for i, name in enumerate(sorted(set(classes_g.values()) | set(classes_c.values())))}
        cg, cc = _coded(golden["semantic"], classes_g, class_index, xp=xp), _coded(candidate["semantic"], classes_c, class_index, xp=xp)
        with np.errstate(invalid="ignore"):
            depth = xp.abs(xp.asarray(golden["distance"], dtype=xp.float64).reshape(swapped.shape) - xp.asarray(candidate["distance"], dtype=xp.float64).reshape(swapped.shape))
        # NaN from two infinite background distances compares false, so background never counts as a tie
        ties = swapped & (pg >= 0) & (pc >= 0) & (cg >= 0) & (cg == cc) & (depth <= tie_depth_m)
    return swapped, ties, pg, pc, prim_names


def tie_mask(golden: Mapping[str, Any], candidate: Mapping[str, Any], *, tie_depth_m: float, xp: Any = np) -> Any:
    """Pixels where the candidate shows another prim of the same class at unchanged depth: a coincident surface the renderer resolved differently this launch."""
    return _swaps(golden, candidate, tie_depth_m, xp=xp)[1]


def untie(candidate: Any, golden: Any, ties: Any, *, xp: Any = np) -> Any:
    """The candidate image with its tie pixels taken from the golden image, so image metrics read a tie as unchanged; a real change at such a pixel moves its depth or class and is no tie."""
    candidate, golden, ties = xp.asarray(candidate), xp.asarray(golden), xp.asarray(ties, dtype=bool)
    if candidate.shape != golden.shape or candidate.shape[:2] != ties.shape:
        raise ValueError(f"shapes differ: candidate {candidate.shape}, golden {golden.shape}, ties {ties.shape}")
    mask = ties if candidate.ndim == 2 else ties[..., None]
    return xp.where(mask, golden, candidate)


def instance_ties(golden: Mapping[str, Any], candidate: Mapping[str, Any], *, tie_depth_m: float, top: int = 3, xp: Any = np) -> dict[str, Any]:
    """Pixels whose instance prim differs between two prims of one class at unchanged depth: coincident surfaces whose ownership the renderer resolves per launch, never geometry that moved."""
    swapped, ties, pg, pc, names = _swaps(golden, candidate, tie_depth_m, xp=xp)
    count = int(ties.sum())
    pairs: dict[str, int] = {}
    if count:
        width = len(names) + 1
        coded = xp.bincount(((xp.minimum(pg, pc)[ties] + 1) * width + (xp.maximum(pg, pc)[ties] + 1)).ravel(), minlength=width * width)
        order = [int(i) for i in xp.argsort(-coded)[:top].tolist() if int(coded[int(i)])]
        pairs = {f"{names[code // width - 1]}|{names[code % width - 1]}": int(coded[code]) for code in order}
    return {"swapped_pixels": int(swapped.sum()), "tie_pixels": count, "tie_pairs": pairs}


def moved_instance_region(golden: Mapping[str, Any], candidate: Mapping[str, Any], region: Any, *, tie_depth_m: float | None = None, xp: Any = np) -> dict[str, float]:
    """Where the instance map changed (a pixel shows a different prim, or a prim appears or vanishes) and how concentrated those pixels are in the region; with a tie depth, ties between coincident surfaces are counted apart and never as moved."""
    swapped, ties, _, _, _ = _swaps(golden, candidate, tie_depth_m, xp=xp)
    moved = swapped & ~ties
    region = xp.asarray(region, dtype=bool)
    moved_count = float(moved.sum())
    region_share = float(region.mean())
    inside = float((moved & region).sum())
    inside_share = inside / moved_count if moved_count else 0.0
    return {"moved_pixels": moved_count, "tie_pixels": float(ties.sum()), "moved_inside": inside, "inside_share": inside_share, "region_share": region_share, "enrichment": inside_share / region_share if region_share else 0.0}


LABEL_VERDICTS = ("unchanged", "accepted_geometry", "semantic_drift", "regression")


def label_verdict(*, drifted: bool, relabelled: int, annotated: bool, enrichment: float | None, detect_ratio: float, relabel_min_pixels: int = 0) -> str:
    """A relabel is semantic drift whatever the annotation; a class-share move with no relabel is an accepted geometry change only on an annotated arm whose moved instances concentrate in the annotated region."""
    if relabelled > relabel_min_pixels:
        return "semantic_drift"
    if not drifted:
        return "unchanged"
    if annotated and enrichment is not None and enrichment >= detect_ratio:
        return "accepted_geometry"
    return "regression"



VIEW_FAILURES = ("missing_buffer", "semantic_drift", "regression")


def view_verdict(*, missing: Iterable[str], breached: Iterable[str], label: str, annotated: bool, localized: bool | None) -> str:
    """One candidate view against the golden set: a missing buffer, semantic drift or an unannotated or unlocalized change fails; an annotated change inside its region is accepted; no breach and no label move passes."""
    if list(missing):
        return "missing_buffer"
    if label in ("semantic_drift", "regression"):
        return label
    if list(breached):
        return "accepted_change" if annotated and localized else "regression"
    return "accepted_change" if label == "accepted_geometry" else "pass"
