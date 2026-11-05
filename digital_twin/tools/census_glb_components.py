#!/usr/bin/env python3
"""Census of a source GLB for a target rebuild: every mesh instance with its materials, connected components and scene-frame bounds, the welded bodies split into spatial regions of their components, and contact sheets that highlight each instance and each region on the whole model, rendered on the GPU with depth-tested face ids."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cupy as cp  # face-id rasterisation and shading on the granted device
import numpy as np  # host-side geometry bookkeeping
import pandas as pd  # census tables
from PIL import Image, ImageDraw  # contact sheet tiles and labels
from pxr import Usd  # alignment record of the reference package's geometry layer
from scipy.sparse import coo_matrix  # component adjacency for region labelling
from scipy.sparse.csgraph import connected_components  # single-linkage regions from the adjacency

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))

from dtlib import camerafit, gltf_inventory, roman_commissioning as rc, silhouette  # noqa: E402


def knob(name: str, default: str) -> str:
    """Environment knob with its documented default."""
    return os.environ.get(name, default)


def alignment(layer: Path) -> dict:
    """Scale, rotation and centre the reference package applied to the glTF frame, read from its geometry layer."""
    stage = Usd.Stage.Open(str(layer))
    record = stage.GetPrimAtPath("/World/RomanObservatory").GetCustomData()["dt"]["alignment"]
    return {"m_per_gltf_unit": float(record["m_per_gltf_unit"]), "rotation": np.array(json.loads(record["rotation"]), dtype=float), "centre_removed_m": np.array(record["centre_removed_m"], dtype=float), "source_sha256": record["source_sha256"]}


def regions(points: np.ndarray, faces: np.ndarray, labels: np.ndarray, gap_m: float) -> tuple[np.ndarray, pd.DataFrame]:
    """Join components that share a gap-sized voxel, on two grids offset by half a voxel, sampled at vertices and triangle centroids (single linkage at roughly the gap)."""
    islands, inverse = np.unique(labels, return_inverse=True)
    tri_pts = points[faces]
    lo = np.full((islands.size, 3), np.inf)
    hi = np.full((islands.size, 3), -np.inf)
    np.minimum.at(lo, inverse, tri_pts.min(axis=1))
    np.maximum.at(hi, inverse, tri_pts.max(axis=1))
    centre = (lo + hi) / 2.0
    samples = np.vstack([tri_pts.reshape(-1, 3), tri_pts.mean(axis=1)])
    owner = np.concatenate([np.repeat(inverse, 3), inverse])
    edges = []
    for shift in (0.0, 0.5):
        cells = np.floor(samples / gap_m + shift).astype(np.int64)
        _, cell_id = np.unique(cells, axis=0, return_inverse=True)
        pairs = np.unique(np.column_stack([cell_id.ravel(), owner]), axis=0)
        same = pairs[1:, 0] == pairs[:-1, 0]
        edges.append(np.column_stack([pairs[:-1, 1][same], pairs[1:, 1][same]]))
    edges = np.vstack(edges)
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(islands.size, islands.size))
    count, region_of_island = connected_components(graph, directed=False)
    tris = np.bincount(inverse, minlength=islands.size)
    rows = []
    for r in range(count):
        members = region_of_island == r
        rows.append({"region": r, "components": int(members.sum()), "triangles": int(tris[members].sum()), "min_m": lo[members].min(axis=0).round(3).tolist(), "max_m": hi[members].max(axis=0).round(3).tolist(), "extent_m": (hi[members].max(axis=0) - lo[members].min(axis=0)).round(3).tolist(), "centroid_m": centre[members].mean(axis=0).round(3).tolist()})
    table = pd.DataFrame(rows).sort_values("triangles", ascending=False).reset_index(drop=True)
    rank = {int(r): i for i, r in enumerate(table["region"])}
    table["region"] = range(len(table))
    return np.array([rank[int(region_of_island[i])] for i in inverse]), table


def lambert(raster: silhouette.Rasteriser, normals: cp.ndarray, view: dict, subset: cp.ndarray | None) -> tuple[cp.ndarray, cp.ndarray]:
    """Headlight Lambert term and coverage from the nearest face per pixel, over all faces or a subset."""
    ids = raster.face_ids(np.array(view["position"]), np.array(view["look_at"]), np.array(view["up"]), subset=subset)
    hit = ids >= 0
    to_cam = cp.asarray(np.array(view["position"]) - np.array(view["look_at"]), dtype=cp.float64)
    to_cam /= cp.linalg.norm(to_cam)
    return 0.25 + 0.75 * cp.abs(normals[cp.where(hit, ids, 0)] @ to_cam), hit


def xray(raster: silhouette.Rasteriser, normals: cp.ndarray, view: dict, part: cp.ndarray, base: tuple[cp.ndarray, cp.ndarray]) -> np.ndarray:
    """The whole model dimmed grey with the part drawn over it in green from its own depth test, so hidden internal parts still show."""
    base_lam, base_hit = base
    img = cp.where(base_hit[..., None], (base_lam * 90.0)[..., None] * cp.ones(3), cp.asarray([18.0, 18.0, 18.0]))
    part_lam, part_hit = lambert(raster, normals, view, part)
    img = cp.where(part_hit[..., None], part_lam[..., None] * cp.asarray([118.0, 185.0, 0.0]), img)
    return cp.asnumpy(cp.clip(img, 0, 255).astype(cp.uint8))


def label(tile: np.ndarray, text: str) -> np.ndarray:
    """Tile with a one-line caption bar."""
    img = Image.fromarray(tile)
    ImageDraw.Draw(img).text((6, 4), text, fill=(118, 185, 0))
    return np.asarray(img)


def main() -> int:
    """Command-line entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glb", type=Path, required=True, help="source GLB (the installed raw file)")
    parser.add_argument("--geometry-layer", type=Path, required=True, help="the reference package's geometry layer carrying the alignment record")
    parser.add_argument("--comparison-spec", type=Path, required=True, help="spec whose views the sheets reuse")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, help="proposed node to class mapping (node, proposed_class columns) to render as a class-coloured overview")
    args = parser.parse_args()
    width, height = int(knob("DT_CENSUS_WIDTH", "640")), int(knob("DT_CENSUS_HEIGHT", "360"))
    weld = int(knob("DT_CENSUS_WELD_DECIMALS", "3"))
    gap_m = float(knob("DT_CENSUS_REGION_GAP_M", "0.05"))
    min_components = int(knob("DT_CENSUS_REGION_MIN_COMPONENTS", "50"))
    view_names = knob("DT_CENSUS_VIEWS", "aperture_three_quarter_sun,rear_three_quarter_antisun").split(",")
    focal_mm, aperture_mm, fill = float(knob("DT_CENSUS_FOCAL_MM", "35")), float(knob("DT_CENSUS_APERTURE_MM", "20.955")), float(knob("DT_CENSUS_FILL", "0.9"))
    block = int(knob("DT_CENSUS_RASTER_BLOCK", "256"))
    batch = int(knob("DT_CENSUS_RASTER_BATCH", "16"))
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    device = cp.cuda.runtime.getDeviceProperties(0)
    print(f"[CENSUS] glb={args.glb} layer={args.geometry_layer} device={device['name'].decode()} {width}x{height} weld_decimals={weld} region_gap_m={gap_m} min_components={min_components} views={view_names} job={os.environ.get('SLURM_JOB_ID', 'absent')}", flush=True)

    align = alignment(args.geometry_layer)
    sha = gltf_inventory.sha256_file(args.glb)
    if sha != align["source_sha256"]:
        raise SystemExit(f"GLB sha256 {sha[:16]} differs from the layer's source {align['source_sha256'][:16]}")
    gltf, binary = gltf_inventory.read_glb(args.glb)
    inventory = gltf_inventory.inventory(args.glb)
    rows, all_pts, all_faces, face_inst, offset = [], [], [], [], 0
    region_tables, face_region = {}, []
    for inst in inventory["instances"]:
        pts, faces = rc.instance_geometry(gltf, binary, [inst["node"]])
        scene = (pts @ align["rotation"].T) * align["m_per_gltf_unit"] - align["centre_removed_m"]
        labels = rc.cell_islands(pts, faces, weld)
        components = int(np.unique(labels).size)
        lo, hi = scene.min(axis=0), scene.max(axis=0)
        rows.append({"node": inst["node"], "node_name": inst["node_name"], "mesh_name": inst["mesh_name"], "materials": ",".join(inst["materials"]), "triangles": int(len(faces)), "components": components, "min_m": lo.round(3).tolist(), "max_m": hi.round(3).tolist(), "extent_m": (hi - lo).round(3).tolist(), "centroid_m": scene.mean(axis=0).round(3).tolist()})
        if components >= min_components:
            region_of_face, table = regions(scene, faces, labels, gap_m)
            table.insert(0, "node", inst["node"])
            region_tables[inst["node"]] = table
            face_region.append(region_of_face)
            print(f"[CENSUS regions] node={inst['node']} name={inst['node_name']} components={components} regions={len(table)} largest_tris={table['triangles'].head(5).tolist()}", flush=True)
        else:
            face_region.append(np.full(len(faces), -1))
        all_pts.append(scene)
        all_faces.append(faces + offset)
        face_inst.append(np.full(len(faces), inst["node"]))
        offset += len(pts)
    points, faces = np.vstack(all_pts), np.vstack(all_faces)
    face_inst, face_region = np.concatenate(face_inst), np.concatenate(face_region)
    census = pd.DataFrame(rows).sort_values("triangles", ascending=False)
    census.to_csv(out / "census_instances.csv", index=False)
    regions_df = pd.concat(region_tables.values(), ignore_index=True) if region_tables else pd.DataFrame()
    regions_df.to_csv(out / "census_regions.csv", index=False)
    print(f"[CENSUS table] instances={len(census)} triangles={int(census['triangles'].sum()):,} welded_bodies={len(region_tables)} regions={len(regions_df)} csv={out / 'census_instances.csv'}", flush=True)

    raster = silhouette.Rasteriser(points, faces, width=width, height=height, focal_mm=focal_mm, aperture_mm=aperture_mm, block=block, batch=batch)
    tri = cp.asarray(points[faces])
    normals = cp.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= cp.maximum(cp.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    lo, hi = points.min(axis=0), points.max(axis=0)
    spec = json.loads(args.comparison_spec.read_text(encoding="utf-8"))
    views = [camerafit.fitted_view(v["name"], v["direction"], lo, hi, focal_mm=focal_mm, aperture_mm=aperture_mm, aspect=width / height, fill=fill, up=np.array([0.0, 0.0, 1.0])) for v in spec["views"] if v["name"] in view_names]
    face_inst_gpu, face_region_gpu = cp.asarray(face_inst), cp.asarray(face_region)
    bases = [lambert(raster, normals, v, None) for v in views]

    tiles = []
    for _, row in census.iterrows():
        part = cp.nonzero(face_inst_gpu == row["node"])[0]
        strip = np.hstack([xray(raster, normals, v, part, b) for v, b in zip(views, bases, strict=True)])
        tiles.append(label(strip, f"node {row['node']} {row['node_name'][:28]} | {row['materials'][:40]} | {row['triangles']:,} tris, {row['components']:,} comps"))
    sheet = np.vstack(tiles)
    Image.fromarray(sheet).save(out / "census_instances_sheet.png")
    print(f"[CENSUS sheet] instances={len(tiles)} px={sheet.shape[1]}x{sheet.shape[0]} path={out / 'census_instances_sheet.png'}", flush=True)

    region_tiles = []
    for node, table in region_tables.items():
        for _, row in table.iterrows():
            if row["triangles"] < int(knob("DT_CENSUS_REGION_MIN_TRIANGLES", "200")):
                continue
            part = cp.nonzero((face_inst_gpu == node) & (face_region_gpu == row["region"]))[0]
            strip = np.hstack([xray(raster, normals, v, part, b) for v, b in zip(views, bases, strict=True)])
            region_tiles.append(label(strip, f"node {node} region {row['region']} | {row['triangles']:,} tris, {row['components']} comps | extent {row['extent_m']} m"))
    # a welded body that stays one region is shown in slabs along the boresight so the owner can see what lies where
    slab_m = float(knob("DT_CENSUS_SLAB_M", "1.0"))
    centroids = cp.asarray(points[faces].mean(axis=1))
    for node, table in region_tables.items():
        share = table["triangles"].iloc[0] / table["triangles"].sum()
        if share < float(knob("DT_CENSUS_SLAB_SHARE", "0.8")):
            continue
        in_node = face_inst_gpu == node
        xs = centroids[:, 0]
        lo_x, hi_x = float(xs[in_node].min()), float(xs[in_node].max())
        for k, x0 in enumerate(np.arange(lo_x, hi_x, slab_m)):
            part = cp.nonzero(in_node & (xs >= x0) & (xs < x0 + slab_m))[0]
            if part.size == 0:
                continue
            strip = np.hstack([xray(raster, normals, v, part, b) for v, b in zip(views, bases, strict=True)])
            region_tiles.append(label(strip, f"node {node} slab {k} x {x0:.2f} to {x0 + slab_m:.2f} m | {int(part.size):,} tris (largest region holds {share:.0%})"))
    if region_tiles:
        Image.fromarray(np.vstack(region_tiles)).save(out / "census_regions_sheet.png")
    mapping_tiles = 0
    if args.mapping:
        mapping = pd.read_csv(args.mapping)
        classes = sorted(mapping["proposed_class"].unique())
        palette = np.array([[118, 185, 0], [77, 163, 255], [255, 140, 66], [229, 192, 123], [198, 120, 221], [86, 182, 194], [224, 108, 117], [152, 195, 121], [209, 154, 102], [97, 175, 239], [190, 80, 70], [171, 178, 191], [255, 214, 0], [0, 200, 150], [140, 90, 200]], dtype=float)
        colour_of_node = {int(r["node"]): palette[classes.index(r["proposed_class"]) % len(palette)] for _, r in mapping.iterrows()}
        unmapped = sorted(set(census["node"]) - set(colour_of_node))
        face_colour = cp.asarray(np.array([colour_of_node.get(int(n), np.array([60.0, 60.0, 60.0])) for n in face_inst]))
        strips = []
        for v in views:
            ids = raster.face_ids(np.array(v["position"]), np.array(v["look_at"]), np.array(v["up"]))
            hit = ids >= 0
            to_cam = cp.asarray(np.array(v["position"]) - np.array(v["look_at"]), dtype=cp.float64)
            to_cam /= cp.linalg.norm(to_cam)
            lam = 0.3 + 0.7 * cp.abs(normals[cp.where(hit, ids, 0)] @ to_cam)
            img = cp.where(hit[..., None], face_colour[cp.where(hit, ids, 0)] * lam[..., None], cp.asarray([18.0, 18.0, 18.0]))
            strips.append(cp.asnumpy(cp.clip(img, 0, 255).astype(cp.uint8)))
        overview = Image.fromarray(np.hstack(strips))
        legend_h = 22 * (len(classes) + 1)
        canvas = Image.new("RGB", (overview.width, overview.height + legend_h), (18, 18, 18))
        canvas.paste(overview, (0, 0))
        draw = ImageDraw.Draw(canvas)
        for i, name in enumerate(classes):
            count = int((mapping["proposed_class"] == name).sum())
            draw.rectangle([8, overview.height + 4 + 22 * i, 26, overview.height + 20 + 22 * i], fill=tuple(int(c) for c in palette[i % len(palette)]))
            draw.text((34, overview.height + 6 + 22 * i), f"{name} ({count} instances)", fill=(232, 232, 232))
        draw.text((8, overview.height + 6 + 22 * len(classes)), f"unmapped instances: {unmapped or 'none'} (dark grey)", fill=(232, 232, 232))
        canvas.save(out / "census_mapping_overview.png")
        mapping_tiles = len(classes)
        print(f"[CENSUS mapping] classes={len(classes)} mapped={len(colour_of_node)} unmapped={len(unmapped)} path={out / 'census_mapping_overview.png'}", flush=True)
    summary = {"schema": "dt-glb-census-v1", "mapping": str(args.mapping) if args.mapping else None, "mapping_classes": mapping_tiles, "glb": str(args.glb), "glb_sha256": sha, "geometry_layer": str(args.geometry_layer), "alignment": {"m_per_gltf_unit": align["m_per_gltf_unit"], "rotation": align["rotation"].tolist(), "centre_removed_m": align["centre_removed_m"].tolist()}, "instances": len(census), "triangles": int(census["triangles"].sum()), "welded_bodies": {str(k): len(v) for k, v in region_tables.items()}, "region_tiles": len(region_tiles), "knobs": {"width": width, "height": height, "weld_decimals": weld, "region_gap_m": gap_m, "region_min_components": min_components, "views": view_names, "focal_mm": focal_mm, "fill": fill}, "renders": raster.renders, "elapsed_s": round(time.time() - started, 1), "job": os.environ.get("SLURM_JOB_ID", "absent")}
    (out / "census_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"[CENSUS done] instances={len(census)} region_tiles={len(region_tiles)} renders={raster.renders} elapsed_s={summary['elapsed_s']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
