"""Healthy-against-damaged change counts outside each damage's dilated mask and beyond its labelled patch, from the 8-bit PNGs every sealed scene record keeps; front-lit presets should change nothing beyond the patch, so a count there is a light leak or a shading defect."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cupy as cp
import numpy as np
from cupyx.scipy import ndimage
from PIL import Image

RGB_LEVEL = float(os.environ.get("AUDIT_RGB_LEVEL", "2.0"))  # 8-bit counts, as the release difference audit
NORMAL_LEVEL = float(os.environ.get("AUDIT_NORMAL_LEVEL", "1.0"))  # 8-bit counts of the encoded normals, as the release difference audit
DILATE_PX = int(os.environ.get("AUDIT_DILATE_PX", "8"))  # mask dilation, as the release difference audit
LEAK_LEVEL = float(os.environ.get("AUDIT_LEAK_LEVEL", "16"))  # 8-bit counts a leak exceeds: leaked light reads about 73 counts over the dark film, render-noise decorrelation stays under 6
PATCH_TOKEN = os.environ.get("AUDIT_PATCH_TOKEN", "/Damage_")  # instance path segment the damage layers author their patch under
SUFFIX = "__damage_mask.npy"


def load(path: Path) -> cp.ndarray:
    """One 8-bit RGB or encoded-normals PNG on the device as float32 counts."""
    return cp.asarray(np.asarray(Image.open(path).convert("RGB"))).astype(cp.float32)


def masks(outputs: Path) -> dict[tuple[str, str, str], list[Path]]:
    """Damage masks per render stem, preset and view, named key__preset__view or key__part__preset__view, from the renders folder or the scene masks folders; the stem is scene__preset__view where the run names its renders by scene, else preset__view."""
    renders = outputs / "renders"
    found: dict[tuple[str, str, str], dict[str, Path]] = {}
    for path in sorted(list(renders.glob(f"*{SUFFIX}")) + list(outputs.glob(f"scenes/*/masks/*{SUFFIX}"))):
        tokens = path.name[: -len(SUFFIX)].split("__")
        if len(tokens) < 3:
            continue
        preset, view = tokens[-2], tokens[-1]
        scene = path.parent.parent.name if path.parent.name == "masks" else None
        stems = ([f"{scene}__{preset}__{view}"] if scene else []) + [f"{preset}__{view}"]
        stem = next((s for s in stems if (renders / f"healthy__{s}__rgb.png").is_file()), None)
        if stem is not None:
            found.setdefault((stem, preset, view), {}).setdefault(path.name, path)
    return {k: list(v.values()) for k, v in found.items()}


def states(renders: Path) -> list[str]:
    """Damaged render states present beside the healthy one."""
    return sorted({p.name.split("__", 1)[0] for p in renders.glob("*__rgb.png")} - {"healthy"})


def patch(renders: Path, state: str, stem: str) -> cp.ndarray | None:
    """Pixels of the labelled damage patch in a damaged render, from its instance segmentation."""
    labels, inst = renders / f"{state}__{stem}.labels.json", renders / f"{state}__{stem}__instance_segmentation.png"
    if not (labels.is_file() and inst.is_file()):
        return None
    table = json.loads(labels.read_text(encoding="utf-8"))["annotators"]["instance_segmentation"]["idToLabels"]
    ids = [int(k) for k, v in table.items() if PATCH_TOKEN in str(v)]
    seg = cp.asarray(np.asarray(Image.open(inst)).astype(np.int64))
    return cp.isin(seg, cp.asarray(ids, dtype=cp.int64)) if ids else cp.zeros(seg.shape, bool)


def check(run: Path) -> list[dict]:
    """Rows for every preset and view with damage masks, against each damaged state that renders it."""
    outputs = run / "outputs"
    renders = outputs / "renders"
    rows = []
    for (stem, preset, view), paths in masks(outputs).items():
        healthy = renders / f"healthy__{stem}__rgb.png"
        if not healthy.is_file():
            continue
        mask = cp.zeros(np.load(paths[0]).shape, bool)
        for p in paths:
            mask |= cp.asarray(np.load(p)).astype(bool)
        near = ndimage.binary_dilation(mask, iterations=DILATE_PX, brute_force=True) if bool(mask.any()) else mask
        base = load(healthy)
        for state in states(renders):
            damaged = renders / f"{state}__{stem}__rgb.png"
            if not damaged.is_file():
                continue
            diff = cp.abs(load(damaged) - base).max(axis=-1)
            rgb = diff > RGB_LEVEL
            nh, nd = renders / f"healthy__{stem}__normals.png", renders / f"{state}__{stem}__normals.png"
            nrm = (cp.abs(load(nd) - load(nh)).max(axis=-1) > NORMAL_LEVEL) if nh.is_file() and nd.is_file() else cp.zeros_like(rgb)
            footprint = patch(renders, state, stem)
            beyond = ~near if footprint is None else ~(near | ndimage.binary_dilation(footprint, iterations=DILATE_PX, brute_force=True))
            outside = diff[~near]
            rows.append({"run": run.parent.name if run.name == "attempt" else run.name, "stem": stem, "damages": "+".join(sorted({p.name.split("__")[0] for p in paths})), "state": state, "preset": preset, "view": view,
                         "mask_px": int(mask.sum()), "patch_px": -1 if footprint is None else int(footprint.sum()),
                         "rgb_changed_outside_px": int((rgb & ~near).sum()), "rgb_changed_in_patch_px": -1 if footprint is None else int((rgb & footprint & ~near).sum()),
                         "rgb_changed_beyond_patch_px": int((rgb & beyond).sum()), "rgb_leak_beyond_patch_px": int(((diff > LEAK_LEVEL) & beyond).sum()), "normals_changed_outside_px": int((nrm & ~near).sum()),
                         "rgb_abs_p99_outside": round(float(cp.percentile(outside, 99)), 3), "rgb_abs_max_outside": round(float(outside.max()), 3), "frame_px": int(rgb.size)})
    return rows


def leak_verdicts(rows: list[dict], presets: set[str], max_px: int, references: list[list[dict]] | None = None, rtol: float = 0.0) -> list[dict]:
    """One verdict per damaged state of a run over its front-lit views, on the beyond-patch pixels changed above the leak level: without references, every count is within max_px; with renders of identical geometry from other launches, every count agrees with the median of the run and those references within max(max_px, rtol times that median), since light through a real opening repeats and a leak through the host holes does not."""
    def counts(table: list[dict]) -> dict[tuple[str, str, str], int]:
        return {(r["state"], r["stem"]): r["rgb_leak_beyond_patch_px"] for r in table if r["preset"] in presets}

    own = counts(rows)
    others = [counts(ref) for ref in references or []]
    out: dict[str, dict] = {}
    for (state, stem), n in own.items():
        peers = [o[(state, stem)] for o in others if (state, stem) in o]
        if references and len(peers) != len(others):
            raise ValueError(f"{state}/{stem} is rendered in the run and missing from a reference")
        centre = float(np.median([n, *peers])) if peers else 0.0
        allowed = max(max_px, rtol * centre) if peers else max_px
        excess = abs(n - centre)
        v = out.setdefault(state, {"run": rows[0]["run"], "state": state, "views": 0, "references": len(others), "worst_view": None, "worst_px": 0, "worst_reference_median_px": None, "worst_excess_px": -1.0})
        v["views"] += 1
        if excess > v["worst_excess_px"]:
            v.update(worst_view=stem, worst_px=n, worst_reference_median_px=centre if peers else None, worst_excess_px=excess, allowed_px=allowed)
    for v in out.values():
        v["status"] = "PASS" if v["worst_excess_px"] <= v["allowed_px"] else "LEAK"
    return list(out.values())
