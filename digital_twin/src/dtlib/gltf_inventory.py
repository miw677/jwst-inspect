"""Read a GLB's node hierarchy, materials and vertex positions into an inventory: per-instance world bounds, centroid and principal axis, and every material factor and texture slot, in the glTF frame (+Y up, metres)."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np  # vertex buffers and transforms

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
COMPONENT_DTYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
TYPE_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
PBR_DEFAULTS = {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 1.0, "roughnessFactor": 1.0}


def sha256_file(path: Path) -> str:
    """Hash one file so the inventory pins the bytes it read."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    """Split a GLB container into its glTF JSON and binary chunk."""
    raw = path.read_bytes()
    magic, _version, length = struct.unpack_from("<III", raw, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"not a GLB container: {path} magic=0x{magic:08X}")
    offset, chunks = 12, {}
    while offset < length:
        chunk_length, chunk_type = struct.unpack_from("<II", raw, offset)
        chunks[chunk_type] = raw[offset + 8 : offset + 8 + chunk_length]
        offset += 8 + chunk_length
    if CHUNK_JSON not in chunks:
        raise ValueError(f"GLB has no JSON chunk: {path}")
    return json.loads(chunks[CHUNK_JSON]), chunks.get(CHUNK_BIN, b"")


def local_matrix(node: dict[str, Any]) -> np.ndarray:
    """Return a node's local 4x4 transform from its matrix or its translation, rotation and scale."""
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    x, y, z, w = np.asarray(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
    s = np.asarray(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    m = np.eye(4)
    m[:3, :3] = r * s[None, :]
    m[:3, 3] = t
    return m


def world_matrices(gltf: dict[str, Any]) -> dict[int, tuple[np.ndarray, list[str]]]:
    """Walk every scene root and return each node's world matrix and its ancestor name path."""
    nodes = gltf.get("nodes", [])
    out: dict[int, tuple[np.ndarray, list[str]]] = {}
    roots = [i for scene in gltf.get("scenes", []) for i in scene.get("nodes", [])]
    stack = [(i, np.eye(4), []) for i in roots]
    while stack:
        index, parent, path = stack.pop()
        node = nodes[index]
        world = parent @ local_matrix(node)
        names = path + [node.get("name", f"node_{index}")]
        out[index] = (world, names)
        stack.extend((child, world, names) for child in node.get("children", []))
    return out


def accessor_array(gltf: dict[str, Any], binary: bytes, index: int) -> np.ndarray:
    """Decode one accessor from the binary chunk into an N by width array."""
    accessor = gltf["accessors"][index]
    if "sparse" in accessor:
        raise ValueError(f"accessor {index} is sparse; the inventory reads dense accessors only")
    view = gltf["bufferViews"][accessor["bufferView"]]
    dtype = np.dtype(COMPONENT_DTYPES[accessor["componentType"]])
    width = TYPE_WIDTH[accessor["type"]]
    count = accessor["count"]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    stride = view.get("byteStride", dtype.itemsize * width)
    rows = np.lib.stride_tricks.as_strided(np.frombuffer(binary, dtype=np.uint8, offset=start, count=stride * (count - 1) + dtype.itemsize * width), shape=(count, dtype.itemsize * width), strides=(stride, 1))
    return np.ascontiguousarray(rows).view(dtype).reshape(count, width)


def material_table(gltf: dict[str, Any]) -> list[dict[str, Any]]:
    """Every material with each PBR factor resolved against the glTF default and every texture slot named."""
    textures, images = gltf.get("textures", []), gltf.get("images", [])

    def image_of(slot: dict[str, Any] | None) -> str | None:
        if not slot:
            return None
        source = textures[slot["index"]].get("source")
        return images[source].get("name", f"image_{source}") if source is not None else None

    table = []
    for index, material in enumerate(gltf.get("materials", [])):
        pbr = material.get("pbrMetallicRoughness", {})
        specular = material.get("extensions", {}).get("KHR_materials_specular", {})
        table.append({
            "index": index,
            "name": material.get("name", f"material_{index}"),
            "baseColorFactor": pbr.get("baseColorFactor", PBR_DEFAULTS["baseColorFactor"]),
            "metallicFactor": pbr.get("metallicFactor", PBR_DEFAULTS["metallicFactor"]),
            "roughnessFactor": pbr.get("roughnessFactor", PBR_DEFAULTS["roughnessFactor"]),
            "emissiveFactor": material.get("emissiveFactor", [0.0, 0.0, 0.0]),
            "alphaMode": material.get("alphaMode", "OPAQUE"),
            "doubleSided": bool(material.get("doubleSided", False)),
            "baseColorTexture": image_of(pbr.get("baseColorTexture")),
            "metallicRoughnessTexture": image_of(pbr.get("metallicRoughnessTexture")),
            "normalTexture": image_of(material.get("normalTexture")),
            "occlusionTexture": image_of(material.get("occlusionTexture")),
            "emissiveTexture": image_of(material.get("emissiveTexture")),
            "specularFactor": specular.get("specularFactor") if specular else None,
            "specularColorFactor": specular.get("specularColorFactor") if specular else None,
            "specularTexture": image_of(specular.get("specularTexture")) if specular else None,
            "specularColorTexture": image_of(specular.get("specularColorTexture")) if specular else None,
            "extensions": sorted(material.get("extensions", {})),
        })
    return table


def instance_table(gltf: dict[str, Any], binary: bytes) -> list[dict[str, Any]]:
    """One row per node carrying a mesh: world bounds, centroid, principal axis and per-primitive material and triangle counts."""
    materials = gltf.get("materials", [])
    rows = []
    for node_index, (world, names) in sorted(world_matrices(gltf).items()):
        node = gltf["nodes"][node_index]
        if "mesh" not in node:
            continue
        mesh = gltf["meshes"][node["mesh"]]
        points, prims = [], []
        for prim in mesh["primitives"]:
            local = accessor_array(gltf, binary, prim["attributes"]["POSITION"]).astype(np.float64)
            homogeneous = np.c_[local, np.ones(len(local))] @ world.T
            points.append(homogeneous[:, :3])
            mode = prim.get("mode", 4)
            count = gltf["accessors"][prim["indices"]]["count"] if "indices" in prim else len(local)
            material = prim.get("material")
            prims.append({"material": materials[material].get("name", f"material_{material}") if material is not None else None, "mode": mode, "triangles": count // 3 if mode == 4 else 0, "vertices": len(local)})
        cloud = np.vstack(points)
        centre = cloud.mean(axis=0)
        _, sv, vt = np.linalg.svd(cloud - centre, full_matrices=False)
        rows.append({
            "node": node_index,
            "node_name": node.get("name", f"node_{node_index}"),
            "node_path": "/".join(names),
            "mesh": node["mesh"],
            "mesh_name": mesh.get("name", f"mesh_{node['mesh']}"),
            "materials": sorted({p["material"] or "" for p in prims}),
            "primitives": prims,
            "triangles": int(sum(p["triangles"] for p in prims)),
            "vertices": int(sum(p["vertices"] for p in prims)),
            "world_min": cloud.min(axis=0).tolist(),
            "world_max": cloud.max(axis=0).tolist(),
            "extent": (cloud.max(axis=0) - cloud.min(axis=0)).tolist(),
            "centroid": centre.tolist(),
            "principal_axis": vt[0].tolist(),
            "principal_spread": (sv / np.sqrt(max(len(cloud) - 1, 1))).tolist(),
        })
    return rows


def inventory(path: Path) -> dict[str, Any]:
    """Full GLB inventory: container facts, materials, images and per-instance geometry in the glTF frame."""
    gltf, binary = read_glb(path)
    instances = instance_table(gltf, binary)
    lo = np.min([r["world_min"] for r in instances], axis=0)
    hi = np.max([r["world_max"] for r in instances], axis=0)
    return {
        "schema": "dt-gltf-inventory-v1",
        "source": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "asset": gltf.get("asset", {}),
        "frame": "glTF 2.0: +Y up, metres, right-handed",
        "extensions_used": gltf.get("extensionsUsed", []),
        "extensions_required": gltf.get("extensionsRequired", []),
        "counts": {k: len(gltf.get(k, [])) for k in ("scenes", "nodes", "meshes", "materials", "textures", "images", "samplers", "accessors", "animations", "skins", "cameras")},
        "triangles": int(sum(r["triangles"] for r in instances)),
        "world_min": lo.tolist(),
        "world_max": hi.tolist(),
        "world_extent": (hi - lo).tolist(),
        "materials": material_table(gltf),
        "images": [{"index": i, "name": img.get("name", f"image_{i}"), "mimeType": img.get("mimeType"), "bufferView_bytes": gltf["bufferViews"][img["bufferView"]]["byteLength"] if "bufferView" in img else None, "uri": img.get("uri")} for i, img in enumerate(gltf.get("images", []))],
        "instances": instances,
    }
