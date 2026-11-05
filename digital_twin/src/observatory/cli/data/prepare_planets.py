"""Extract original NASA image bytes and ring geometry with an explicit axis conversion; a body named in config/observatory/planet_surfaces.json takes its base colour from that georeferenced global mosaic instead."""

import argparse
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from observatory.layout import package_root

study = package_root()
from observatory import planet_surface
from observatory.common import atomic_json, input_directory, knob, sha256
from observatory.inputs import shared_record

p = argparse.ArgumentParser()
p.add_argument("--attempt", type=Path, required=True)
p.add_argument("--surfaces-only", action="store_true", help="write only the bodies named in planet_surfaces.json, leaving every other body's prepared imagery as it stands")
a = p.parse_args()
output = a.attempt / "outputs/textures"
output.mkdir(exist_ok=True)
records = []
surfaces = planet_surface.config(study)["bodies"]


def mosaic_identity(entry):
    """The retained mosaic and its source record: a shared raw copy checked against the raw manifest, or the attempt's own copy checked against its .source.json."""
    root = input_directory(a.attempt, "surfaces")
    path = root / entry["raw_relpath"]
    if root.is_relative_to(a.attempt):
        record = json.loads(path.with_name(path.name + ".source.json").read_text())
        if record["url"] != entry["url"] or sha256(path) != record["sha256"]:
            raise ValueError(f"attempt mosaic {path} does not match its source record")
        print(f"[source hit] path={path} retrieved_at={record['retrieved_at']} age_s={time.time() - path.stat().st_mtime:.1f}", flush=True)
    else:
        record = shared_record(entry["url"], path, {"product": entry["product"], "license": entry["license"]})
    if entry["sha256"] != "pending first retrieval" and record["sha256"] != entry["sha256"]:
        raise ValueError(f"mosaic {path} sha256 {record['sha256']} differs from the configured pin {entry['sha256']}")
    return path, record


def surface_texture(body, entry):
    """Write a body's base colour from its mosaic as a 2:1 equirectangular grey texture and drop the glTF mesh, so the build draws the SPICE ellipsoid whose texture coordinates match it."""
    started = time.perf_counter()
    path, record = mosaic_identity(entry)
    geo = planet_surface.frame(path, entry["sphere_radius_m"])
    extent = planet_surface.check_global(geo)
    band = planet_surface.read_band(path, geo)
    print(f"[PLANET SURFACE before] body={body} mosaic={path} raster={geo['width']}x{geo['height']} extent={geo['extent_deg']} device=cuda job={os.environ.get('SLURM_JOB_ID', 'absent')}", flush=True)
    coverage = planet_surface.audit(band, geo["nodata"])
    verdict = planet_surface.check_coverage(coverage)
    if not verdict["passed"]:
        raise SystemExit(f"{body}: coverage audit refused the mosaic {path}: {verdict['failures']}")
    width = int(knob("OBS_PLANET_SURFACE_WIDTH", 11520))
    grey, resample = planet_surface.texture(band, geo["nodata"], width)
    target = output / entry["texture"]
    partial = target.with_name(target.name + ".partial.png")
    Image.fromarray(np.repeat(grey[:, :, None], 3, axis=2)).save(partial)
    partial.replace(target)
    dropped = []
    for stale in (output / f"{body}_mesh.npz", output / f"{body}_normal.png"):
        if stale.exists() or stale.is_symlink():
            stale.unlink()
            dropped.append(stale.name)
    elapsed = time.perf_counter() - started
    print(f"[PLANET SURFACE after] body={body} texture={target} size={resample['texture']} factor={resample['factor']} empty_cells={resample['empty_cells']} nodata={coverage['nodata_fraction']:.6f} caps={coverage['north_cap_nodata_fraction']:.6f}/{coverage['south_cap_nodata_fraction']:.6f} dropped={dropped} elapsed_s={elapsed:.1f}", flush=True)
    return {
        "source": str(path),
        "source_sha256": record["sha256"],
        "source_url": record["url"],
        "source_retrieved_at": record["retrieved_at"],
        "product": entry["product"],
        "license": entry["license"],
        "role": "base colour of the surface; replaces the glTF texture and mesh, so the build draws the SPICE ellipsoid with equirectangular texture coordinates",
        "projection": entry["projection"],
        "frame": geo,
        "extent_check": extent,
        "coverage": coverage,
        "coverage_verdict": verdict,
        "resample": resample,
        "output": str(target),
        "sha256": sha256(target),
        "dropped_glb_outputs": dropped,
        "processing": "mosaic DN area-averaged to the texture grid on the device and written as equal R, G and B, sRGB-encoded like the NASA asset textures; no stretch",
        "elapsed_s": elapsed,
    }


for source in [] if a.surfaces_only else sorted((a.attempt / "inputs/planet_models").glob("*.glb")):
    if source.stem in surfaces:
        print(f"[PLANET SURFACE] body={source.stem} skips its glTF imagery and mesh; {surfaces[source.stem]['product']} is its base colour", flush=True)
        continue
    raw = source.read_bytes()
    magic, version, length = struct.unpack_from("<III", raw)
    if magic != 0x46546C67 or version != 2 or length != len(raw):
        raise ValueError(f"invalid glTF binary {source}")
    size, kind = struct.unpack_from("<II", raw, 12)
    document = json.loads(raw[20 : 20 + size])
    binary = memoryview(raw)[28 + size :]
    # texture roles come from the glTF materials, never from image order: the Mars asset lists its normal map first (mars_norm.jpg) and the colour map second
    materials = document.get("materials", [])
    textures = document.get("textures", [])
    surface_material = materials[document["meshes"][0]["primitives"][0]["material"]]
    roles = {}
    base = surface_material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
    if base is None:
        raise ValueError(f"{source.stem}: the surface material has no base colour texture")
    roles[textures[base["index"]]["source"]] = ("", "base colour (pbrMetallicRoughness.baseColorTexture) of the surface material")
    normal = surface_material.get("normalTexture")
    if normal is not None:
        roles[textures[normal["index"]]["source"]] = ("_normal", "normal map (normalTexture) of the surface material; exported for record, not bound")
    if source.stem == "Saturn":
        ring_material = materials[document["meshes"][1]["primitives"][0]["material"]]
        ring_base = ring_material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if ring_base is None:
            raise ValueError("Saturn: the ring material has no base colour texture")
        roles[textures[ring_base["index"]]["source"]] = ("_rings", "base colour of the ring material")
    for i, image in enumerate(document["images"]):
        if i not in roles:
            raise ValueError(f"{source.stem}: image {i} ({image.get('name')}) has no material role; refusing to guess")
        suffix, role = roles[i]
        view = document["bufferViews"][image["bufferView"]]
        target = output / f"{source.stem}{suffix}.png"
        payload = binary[view.get("byteOffset", 0) : view.get("byteOffset", 0) + view["byteLength"]]
        if image["mimeType"] != "image/png":
            raise ValueError(f"unsupported source texture MIME {image}")
        # a hydrated attempt links its textures to the read-only publication; the replace swaps the attempt's own entry and never writes through the link
        partial = target.with_name(target.name + ".partial")
        partial.write_bytes(payload)
        partial.replace(target)
        records.append(
            {
                "source": str(source),
                "source_sha256": sha256(source),
                "image_name": image.get("name"),
                "image_index": i,
                "role": role,
                "output": str(target),
                "sha256": sha256(target),
                "processing": "verbatim embedded image bytes; longitude registration follows the asset's own UV set",
            }
        )

    def accessor(index):
        value = document["accessors"][index]
        view = document["bufferViews"][value["bufferView"]]
        if "byteStride" in view or "sparse" in value:
            raise ValueError("interleaved or sparse geometry requires a supported asset importer")
        dtype = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[value["componentType"]]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[value["type"]]
        start = view.get("byteOffset", 0) + value.get("byteOffset", 0)
        return np.frombuffer(binary, dtype=dtype, count=value["count"] * width, offset=start).reshape(-1, width).copy()

    surface = document["meshes"][0]["primitives"][0]
    node = next(n for n in document["nodes"] if n.get("mesh") == 0)
    if any(k in node for k in ("matrix", "translation", "scale", "children")):
        raise ValueError(f"planet asset requires hierarchical transform import: {node}")
    position = accessor(surface["attributes"]["POSITION"]).astype(float)
    if "rotation" in node:
        position = Rotation.from_quat(node["rotation"]).apply(position)
    position = position[:, [0, 2, 1]]
    position[:, 1] *= -1
    center = (position.max(0) + position.min(0)) / 2
    source_radii = (position.max(0) - position.min(0)) / 2
    uv = accessor(surface["attributes"]["TEXCOORD_0"])
    uv[:, 1] = 1 - uv[:, 1]
    np.savez_compressed(
        output / f"{source.stem}_mesh.npz", position_unit_ellipsoid=(position - center) / source_radii, uv=uv, indices=accessor(surface["indices"]).ravel()
    )
    if source.stem == "Saturn":
        ring = document["meshes"][1]["primitives"][0]
        radius = max(np.linalg.norm(accessor(surface["attributes"]["POSITION"])[:, [0, 2]], axis=1))
        points = accessor(ring["attributes"]["POSITION"])[:, [0, 2, 1]]
        points[:, 1] *= -1
        uv = accessor(ring["attributes"]["TEXCOORD_0"])
        uv[:, 1] = 1 - uv[:, 1]
        np.savez_compressed(output / "Saturn_rings.npz", position_equatorial_radii=points / radius, uv=uv, indices=accessor(ring["indices"]).ravel())
for body, entry in surfaces.items():
    records.append({"body": body, **surface_texture(body, entry)})
atomic_json(output / ("planet_surface_manifest.json" if a.surfaces_only else "planet_asset_manifest.json"), records)
print(f"Prepared original planet imagery and Saturn ring geometry: {output}", flush=True)
