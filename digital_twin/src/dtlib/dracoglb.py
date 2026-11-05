"""Decode KHR_draco_mesh_compression geometry in a GLB into uncompressed buffers the pinned asset converter can read."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import struct
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import DracoPy  # google draco codec bindings, pinned in the shared environment (D-058)
import numpy as np  # decoded attribute buffers
from tqdm.auto import tqdm  # per-primitive decode progress

DRACO_EXTENSION = "KHR_draco_mesh_compression"
SCHEMA = "draco_decode_manifest_v1"
GLB_MAGIC = 0x46546C67
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
COMPONENT_FLOAT = 5126
COMPONENT_UINT32 = 5125

# glTF attribute semantic -> (DracoPy DracoMesh field, glTF accessor type, component count)
SEMANTIC_FIELDS = {
    "POSITION": ("points", "VEC3", 3),
    "NORMAL": ("normals", "VEC3", 3),
    "TEXCOORD_0": ("tex_coord", "VEC2", 2),
}


def sha256_file(path: Path) -> str:
    """Hash one file so the manifest pins exact bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    """Parse a GLB container into its glTF JSON and binary chunk."""
    raw = path.read_bytes()
    magic, version, length = struct.unpack_from("<III", raw, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"not a GLB container: {path} magic=0x{magic:08X}")
    offset = 12
    chunks: dict[int, bytes] = {}
    while offset < length:
        chunk_length, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        chunks[chunk_type] = raw[offset : offset + chunk_length]
        offset += chunk_length
    if CHUNK_JSON not in chunks:
        raise ValueError(f"GLB has no JSON chunk: {path}")
    return json.loads(chunks[CHUNK_JSON]), chunks.get(CHUNK_BIN, b"")


def write_glb(path: Path, gltf: dict[str, Any], binary: bytes) -> None:
    """Write a GLB container atomically with 4-byte chunk alignment."""
    payload = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    payload += b" " * (-len(payload) % 4)
    binary += b"\x00" * (-len(binary) % 4)
    total = 12 + 8 + len(payload) + 8 + len(binary)
    blob = struct.pack("<III", GLB_MAGIC, GLB_VERSION, total)
    blob += struct.pack("<II", len(payload), CHUNK_JSON) + payload
    blob += struct.pack("<II", len(binary), CHUNK_BIN) + binary
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(blob)
    tmp.replace(path)


def passthrough(source: Path, dest: Path, gltf: dict[str, Any], started: float) -> dict[str, Any]:
    """Copy a GLB that carries no Draco geometry byte for byte, with the same manifest shape and the counts its accessors declare."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(source.read_bytes())
    tmp.replace(dest)
    accessors = gltf.get("accessors", [])
    prims = [p for mesh in gltf.get("meshes", []) for p in mesh["primitives"]]
    points = sum(int(accessors[p["attributes"]["POSITION"]]["count"]) for p in prims if "POSITION" in p["attributes"])
    faces = sum(int(accessors[p["indices"]]["count"]) // 3 for p in prims if "indices" in p)
    source_sha = sha256_file(source)
    dest_sha = sha256_file(dest)
    if dest_sha != source_sha:
        raise ValueError(f"pass-through copy of {source.name} changed its bytes")
    manifest = {"schema": SCHEMA, "source": str(source), "source_sha256": source_sha, "source_bytes": source.stat().st_size, "dest": str(dest), "dest_sha256": dest_sha, "dest_bytes": dest.stat().st_size, "primitives_decoded": 0, "primitives_total": len(prims), "accessors_rewritten": 0, "points_total": points, "faces_total": faces, "extension_removed": None, "passthrough": f"{source.name} declares no {DRACO_EXTENSION}; its geometry is already uncompressed and was copied unchanged", "dracopy_version": importlib.metadata.version("DracoPy"), "decoded_at_utc": datetime.now(UTC).isoformat(), "elapsed_s": round(time.perf_counter() - started, 3)}
    print(f"[DRACO decode] passthrough primitives={len(prims):,} points={points:,} faces={faces:,} out={dest} sha256={dest_sha[:16]}", flush=True)
    return manifest


def decompress(source: Path, dest: Path) -> dict[str, Any]:
    """Rewrite a fully Draco-compressed GLB as uncompressed geometry and return a manifest of exactly what was decoded; a GLB without Draco passes through unchanged."""
    started = time.perf_counter()
    source_sha = sha256_file(source)
    print(f"[DRACO decode] source={source} bytes={source.stat().st_size:,} sha256={source_sha[:16]} retrieved_at={datetime.now(UTC).isoformat()}", flush=True)
    gltf, binary = read_glb(source)
    declared = set(gltf.get("extensionsRequired", [])) | set(gltf.get("extensionsUsed", []))
    if DRACO_EXTENSION not in declared:
        if any(DRACO_EXTENSION in p.get("extensions", {}) for mesh in gltf.get("meshes", []) for p in mesh["primitives"]):
            raise ValueError(f"{source.name} has Draco primitives without declaring {DRACO_EXTENSION}")
        return passthrough(source, dest, gltf, started)
    unhandled = declared - {DRACO_EXTENSION}
    if unhandled:
        raise ValueError(f"{source.name} declares extensions this rewriter does not handle: {sorted(unhandled)}")
    for index, accessor in enumerate(gltf["accessors"]):
        if "bufferView" in accessor or "sparse" in accessor:
            raise ValueError(f"accessor {index} carries non-draco buffer data; this rewriter only handles fully draco-compressed geometry")
    for index, image in enumerate(gltf.get("images", [])):
        if "bufferView" in image:
            raise ValueError(f"image {index} is embedded in the binary chunk; this rewriter only handles fully draco-compressed geometry")

    old_views = gltf["bufferViews"]
    accessors = gltf["accessors"]
    new_binary = bytearray()
    new_views: list[dict[str, Any]] = []

    def add_view(array: np.ndarray) -> int:
        new_binary.extend(b"\x00" * (-len(new_binary) % 4))
        offset = len(new_binary)
        new_binary.extend(np.ascontiguousarray(array).tobytes())
        new_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(new_binary) - offset})
        return len(new_views) - 1

    primitives = [(mesh_index, prim) for mesh_index, mesh in enumerate(gltf["meshes"]) for prim in mesh["primitives"]]
    rewritten: dict[int, tuple[int, int]] = {}
    points_total = 0
    faces_total = 0
    for mesh_index, prim in tqdm(primitives, desc="draco decode", unit="prim"):
        ext = prim.get("extensions", {}).get(DRACO_EXTENSION)
        if ext is None:
            raise ValueError(f"mesh {mesh_index} has a primitive without {DRACO_EXTENSION}; mixed GLBs are not handled")
        blob_view = int(ext["bufferView"])
        view = old_views[blob_view]
        start = view.get("byteOffset", 0)
        mesh_data = DracoPy.decode(bytes(binary[start : start + view["byteLength"]]))
        targets = [(int(prim["indices"]), None)] + [(int(acc), sem) for sem, acc in prim["attributes"].items()]
        for accessor_index, semantic in targets:
            accessor = accessors[accessor_index]
            if semantic is None:
                payload = np.ascontiguousarray(np.asarray(mesh_data.faces, dtype=np.uint32).reshape(-1))
                if payload.size != accessor["count"]:
                    raise ValueError(f"mesh {mesh_index}: decoded {payload.size} indices but accessor {accessor_index} declares {accessor['count']}")
                fields: dict[str, Any] = {"componentType": COMPONENT_UINT32}
            else:
                if semantic not in SEMANTIC_FIELDS:
                    raise ValueError(f"mesh {mesh_index}: unhandled attribute semantic {semantic}")
                field, type_name, components = SEMANTIC_FIELDS[semantic]
                payload = np.ascontiguousarray(np.asarray(getattr(mesh_data, field), dtype=np.float32).reshape(-1, components))
                if payload.shape[0] != accessor["count"]:
                    raise ValueError(f"mesh {mesh_index} {semantic}: decoded {payload.shape[0]} values but accessor {accessor_index} declares {accessor['count']}")
                fields = {"componentType": COMPONENT_FLOAT, "type": type_name}
                if semantic == "POSITION":
                    fields["min"] = [float(v) for v in payload.min(axis=0)]
                    fields["max"] = [float(v) for v in payload.max(axis=0)]
            previous = rewritten.get(accessor_index)
            if previous is not None:
                # exporters deduplicate accessors whose decoded data repeats across blobs; verify instead of trusting
                previous_blob, previous_view = previous
                if previous_blob != blob_view:
                    stored_view = new_views[previous_view]
                    stored = bytes(new_binary[stored_view["byteOffset"] : stored_view["byteOffset"] + stored_view["byteLength"]])
                    if stored != payload.tobytes():
                        raise ValueError(f"accessor {accessor_index} is shared across draco blobs {previous_blob} and {blob_view} that decode differently; the GLB is ambiguous")
                continue
            view_index = add_view(payload)
            accessor.update({"bufferView": view_index, "byteOffset": 0, **fields})
            rewritten[accessor_index] = (blob_view, view_index)
            if semantic is None:
                faces_total += int(payload.size // 3)
            elif semantic == "POSITION":
                points_total += int(payload.shape[0])
        prim["extensions"].pop(DRACO_EXTENSION)
        if not prim["extensions"]:
            prim.pop("extensions")

    missing = len(accessors) - len(rewritten)
    if missing:
        raise ValueError(f"{missing} accessors were never rewritten; the GLB references geometry this rewriter did not decode")
    gltf["bufferViews"] = new_views
    gltf["buffers"] = [{"byteLength": len(new_binary)}]
    for key in ("extensionsRequired", "extensionsUsed"):
        if key in gltf:
            names = [name for name in gltf[key] if name != DRACO_EXTENSION]
            if names:
                gltf[key] = names
            else:
                gltf.pop(key)
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_glb(dest, gltf, bytes(new_binary))
    elapsed = time.perf_counter() - started
    manifest = {
        "schema": SCHEMA,
        "source": str(source),
        "source_sha256": source_sha,
        "source_bytes": source.stat().st_size,
        "dest": str(dest),
        "dest_sha256": sha256_file(dest),
        "dest_bytes": dest.stat().st_size,
        "primitives_decoded": len(primitives),
        "accessors_rewritten": len(rewritten),
        "points_total": points_total,
        "faces_total": faces_total,
        "extension_removed": DRACO_EXTENSION,
        "dracopy_version": importlib.metadata.version("DracoPy"),
        "decoded_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_s": round(elapsed, 3),
    }
    print(f"[DRACO decode] done primitives={len(primitives):,} points={points_total:,} faces={faces_total:,} out={dest} bytes={manifest['dest_bytes']:,} sha256={manifest['dest_sha256'][:16]} elapsed_s={elapsed:,.1f}", flush=True)
    return manifest
