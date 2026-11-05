#!/usr/bin/env python3
"""Judge a rebuilt inspector render set against its baseline and the supplied references: contact sheets plus measured detail, specular, periodicity and label criteria."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "src"))

from observatory.inspector_metrics import array_module, detail_metrics, foreground_mask, geometry_edges, luminance, periodicity  # noqa: E402

SCHEMA = "inspector-appearance-judgement-v1"
WHOLE_VIEWS = ("front", "rear", "oblique_front_left", "oblique_front_right", "oblique_rear_left", "top", "underside")
# the views the supplied references define: the -Y face straight on and the +Y face from the front-left
REFERENCE_VIEWS = ("front", "rear", "oblique_front_left")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def knob(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def load_view(set_dir: Path, view: str) -> dict[str, np.ndarray] | None:
    sidecar = set_dir / f"{view}.sidecar.json"
    if not sidecar.is_file():
        return None
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    buffers = record["buffers"]
    out = {"rgb": np.load(set_dir / buffers["rgb"]["path"])[..., :3], "depth": np.load(set_dir / buffers["distance_to_camera"]["path"]), "normals": np.load(set_dir / buffers["normals"]["path"])}
    if "semantic_segmentation" in buffers:
        out["semantic"] = np.load(set_dir / buffers["semantic_segmentation"]["path"])
        labels_path = set_dir / record.get("labels_json", "")
        out["labels"] = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.is_file() else {}
    out["sidecar"] = record
    return out


def contact_sheet(rows: list[tuple[str, Image.Image | None]], out: Path, *, thumb_width: int) -> Path:
    tiles = []
    for title, image in rows:
        if image is None:
            tile = Image.new("RGB", (thumb_width, int(thumb_width * 9 / 16)), (18, 18, 18))
        else:
            tile = image.convert("RGB")
            tile = tile.resize((thumb_width, int(thumb_width * tile.height / tile.width)))
        canvas = Image.new("RGB", (tile.width, tile.height + 28), (18, 18, 18))
        canvas.paste(tile, (0, 28))
        ImageDraw.Draw(canvas).text((8, 6), title, fill=(118, 185, 0), font=ImageFont.truetype(FONT, 16))
        tiles.append(canvas)
    height = max(t.height for t in tiles)
    sheet = Image.new("RGB", (sum(t.width for t in tiles), height), (18, 18, 18))
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="baseline render set directory (mission set)")
    parser.add_argument("--candidate", type=Path, required=True, help="candidate render set directory (mission set)")
    parser.add_argument("--candidate-alternate", type=Path, default=None, help="candidate changed-light set directory")
    parser.add_argument("--reference-front", type=Path, required=True, help="supplied render looking at the -Y face (declared view rear)")
    parser.add_argument("--reference-oblique", type=Path, required=True, help="supplied oblique render of the +Y face")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-semantic-classes", type=int, default=int(knob("INSPECTOR_JUDGE_MIN_CLASSES", 5)))
    args = parser.parse_args()
    edge_floor = knob("INSPECTOR_JUDGE_EDGE_FLOOR", 0.08)
    detail_gain = knob("INSPECTOR_JUDGE_DETAIL_GAIN", 1.5)
    geometry_gain = knob("INSPECTOR_JUDGE_GEOMETRY_GAIN", 1.0)
    crease_deg = knob("INSPECTOR_JUDGE_CREASE_DEG", 15.0)
    depth_rel = knob("INSPECTOR_JUDGE_DEPTH_REL", 0.01)
    xp, device = array_module()
    print(f"[JUDGE start] device={device} baseline={args.baseline} candidate={args.candidate}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    prepared = json.loads((args.candidate / "prepared.json").read_text(encoding="utf-8"))
    views = [v["name"] for v in prepared["views"]]
    reference = {"rear": Image.open(args.reference_front), "oblique_front_left": Image.open(args.reference_oblique)}
    ref_metrics = {}
    for name, image in reference.items():
        arr = xp.asarray(np.asarray(image.convert("RGB")))
        mask = luminance(arr, xp) > 0.06
        ref_metrics[name] = detail_metrics(arr, mask, edge_floor=edge_floor, xp=xp)
    rows = []
    criteria: list[dict] = []
    whole_classes: set[str] = set()
    relief_rows: list[tuple[str, dict, dict]] = []
    for view in views:
        base = load_view(args.baseline, view)
        cand = load_view(args.candidate, view)
        alt = load_view(args.candidate_alternate, view) if args.candidate_alternate else None
        row: dict = {"view": view}
        if cand is None:
            criteria.append({"view": view, "criterion": "candidate_present", "passed": False, "detail": "candidate view missing"})
            rows.append(row)
            continue
        crgb, cdepth = xp.asarray(cand["rgb"]), xp.asarray(cand["depth"])
        cmask = foreground_mask(cdepth, xp)
        cm = detail_metrics(crgb, cmask, edge_floor=edge_floor, xp=xp)
        cm.update(geometry_edges(xp.asarray(cand["normals"]), cdepth, cmask, crease_deg=crease_deg, depth_rel=depth_rel, xp=xp))
        row["candidate"] = cm
        if base is not None:
            brgb, bdepth = xp.asarray(base["rgb"]), xp.asarray(base["depth"])
            bmask = foreground_mask(bdepth, xp)
            bm = detail_metrics(brgb, bmask, edge_floor=edge_floor, xp=xp)
            bm.update(geometry_edges(xp.asarray(base["normals"]), bdepth, bmask, crease_deg=crease_deg, depth_rel=depth_rel, xp=xp))
            row["baseline"] = bm
            # geometric relief is judged on the geometry buffers, which textures and lighting cannot inflate; the rgb edge and colour metrics are reported, not gated
            if bm["foreground_pixels"] > 0 and cm["foreground_pixels"] > 0 and (view in WHOLE_VIEWS or view.startswith("orbit")):
                ratio = cm["depth_edge_density"] / max(bm["depth_edge_density"], 1e-6)
                row["geometric_relief_ratio"] = ratio
                relief_rows.append((view, bm, cm))
                if view in REFERENCE_VIEWS:
                    criteria.append({"view": view, "criterion": "geometric_relief_reference_view", "passed": ratio >= geometry_gain, "detail": f"depth-edge density candidate {cm['depth_edge_density']:.4f} vs baseline {bm['depth_edge_density']:.4f} ratio {ratio:.2f} floor {geometry_gain}"})
        if "semantic" in cand:
            info = ((cand.get("labels") or {}).get("annotators", {}).get("semantic_segmentation", {}).get("idToLabels", {}))
            present: dict[str, int] = {}
            ids, counts = np.unique(cand["semantic"][np.asarray(xp.asnumpy(cmask) if xp is not np else cmask)], return_counts=True)
            for value, count in zip(ids.tolist(), counts.tolist(), strict=False):
                entry = info.get(str(value), {})
                joined = entry.get("class", str(value)) if isinstance(entry, dict) else str(entry)
                for token in str(joined).split(","):
                    present[token] = present.get(token, 0) + int(count)
            row["semantic_classes"] = present
            named = {k for k in present if k.upper() not in ("BACKGROUND", "UNLABELLED", "INSPECTOR") and not k.isdigit()}
            if view in WHOLE_VIEWS or view.startswith("orbit"):
                whole_classes |= named
        if view == "close_array_right":
            per = periodicity(crgb, cmask, axis=0, min_period_px=12, max_period_px=200, xp=xp)
            row["cell_periodicity"] = per
            criteria.append({"view": view, "criterion": "array_cell_periodicity", "passed": per["peak"] >= knob("INSPECTOR_JUDGE_PERIOD_PEAK", 0.15), "detail": f"period {per['period_px']} px peak {per['peak']:.3f}"})
        if view == "close_radiator_right":
            per = periodicity(crgb, cmask, axis=1, min_period_px=4, max_period_px=60, xp=xp)
            row["hole_periodicity"] = per
            criteria.append({"view": view, "criterion": "radiator_perforation_periodicity", "passed": per["peak"] >= knob("INSPECTOR_JUDGE_PERIOD_PEAK", 0.15), "detail": f"period {per['period_px']} px peak {per['peak']:.3f}"})
        if view in ("close_ring_left", "close_thrusters_left_top", "close_bus_optics"):
            criteria.append({"view": view, "criterion": "specular_highlights_present", "passed": cm["highlight_fraction"] > knob("INSPECTOR_JUDGE_HIGHLIGHT_MIN", 0.002), "detail": f"highlight fraction {cm['highlight_fraction']:.4f}"})
        if alt is not None:
            argb, adepth = xp.asarray(alt["rgb"]), xp.asarray(alt["depth"])
            am = detail_metrics(argb, foreground_mask(adepth, xp), edge_floor=edge_floor, xp=xp)
            row["candidate_alternate"] = am
            criteria.append({"view": view, "criterion": "changed_light_changes_shading", "passed": abs(am["mean_luminance"] - cm["mean_luminance"]) > knob("INSPECTOR_JUDGE_LIGHT_DELTA", 0.01) or am["foreground_pixels"] == 0, "detail": f"mean luminance mission {cm['mean_luminance']:.4f} alternate {am['mean_luminance']:.4f}"})
        if view in ref_metrics:
            row["reference"] = ref_metrics[view]
            row["reference_edge_ratio"] = cm["edge_density"] / max(ref_metrics[view]["edge_density"], 1e-6)
        tiles = [(f"baseline {view}", Image.open(args.baseline / f"{view}__rgb.png") if base is not None else None), (f"candidate {view}", Image.open(args.candidate / f"{view}__rgb.png"))]
        if alt is not None:
            tiles.append((f"candidate alternate light {view}", Image.open(args.candidate_alternate / f"{view}__rgb.png")))
        if view in reference:
            tiles.append((f"reference ({'-Y face' if view == 'rear' else '+Y oblique'})", reference[view]))
        row["contact_sheet"] = str(contact_sheet(tiles, args.out / f"sheet_{view}.png", thumb_width=int(knob("INSPECTOR_JUDGE_THUMB_PX", 960))))
        rows.append(row)
    if relief_rows:
        # pixel-weighted geometric relief over every whole and orbit view; edge-on views carry few pixels and weigh little
        nb = sum(b["foreground_pixels"] for _, b, _ in relief_rows)
        nc = sum(c["foreground_pixels"] for _, _, c in relief_rows)
        wb = sum(b["depth_edge_density"] * b["foreground_pixels"] for _, b, _ in relief_rows) / max(nb, 1)
        wc = sum(c["depth_edge_density"] * c["foreground_pixels"] for _, _, c in relief_rows) / max(nc, 1)
        criteria.append({"view": "whole", "criterion": "geometric_relief_aggregate", "passed": wc >= geometry_gain * wb, "detail": f"pixel-weighted depth-edge density candidate {wc:.5f} vs baseline {wb:.5f} ratio {wc / max(wb, 1e-9):.3f} floor {geometry_gain} over {len(relief_rows)} views"})
    criteria.append({"view": "whole", "criterion": "semantic_class_coverage", "passed": len(whole_classes) >= args.min_semantic_classes, "detail": f"classes {sorted(whole_classes)} floor {args.min_semantic_classes}"})
    for set_dir, name in ((args.candidate, "candidate_mission"), (args.candidate_alternate, "candidate_alternate")):
        if set_dir is None:
            continue
        verdict_path = set_dir / "capture_verdict.json"
        passed = verdict_path.is_file() and json.loads(verdict_path.read_text(encoding="utf-8"))["status"] == "PASSED"
        criteria.append({"view": "set", "criterion": f"{name}_capture_verdict", "passed": bool(passed), "detail": str(verdict_path)})
    status = "PASSED" if all(c["passed"] for c in criteria) else "FAILED"
    payload = {"schema": SCHEMA, "status": status, "baseline": str(args.baseline), "candidate": str(args.candidate), "candidate_alternate": str(args.candidate_alternate) if args.candidate_alternate else None, "references": {"front": str(args.reference_front), "oblique": str(args.reference_oblique)}, "knobs": {"edge_floor": edge_floor, "detail_gain": detail_gain, "geometry_gain": geometry_gain, "crease_deg": crease_deg, "depth_rel": depth_rel, "min_semantic_classes": args.min_semantic_classes}, "device": device, "criteria": criteria, "views": rows, "reference_metrics": ref_metrics}
    (args.out / "judgement.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for c in criteria:
        print(f"[JUDGE {'pass' if c['passed'] else 'FAIL'}] view={c['view']} criterion={c['criterion']} {c['detail']}", flush=True)
    print(f"[JUDGE done] status={status} criteria={len(criteria)} passed={sum(c['passed'] for c in criteria)} out={args.out / 'judgement.json'}", flush=True)
    return 0 if status == "PASSED" else 1


if __name__ == "__main__":
    sys.exit(main())
