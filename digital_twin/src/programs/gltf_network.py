"""Derive a shading network record from a glTF binary, the appearance authority for targets whose model ships no authoring scene.

The JWST model A network was recovered from its Maya scene; a target published only as a GLB carries its
component identity in the glTF materials instead, so this program reads the JSON chunk (no Draco decode is
needed for material bindings), emits one record per material with its PBR parameters, and, when the converted
reference stage is supplied, joins each material to the stage prims that bind it, mirroring the model A schema.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from datetime import UTC, datetime
from pathlib import Path


def read_gltf_json(glb_path: Path) -> dict:
    """The JSON chunk of a glTF binary."""
    blob = glb_path.read_bytes()
    magic, _version, _length = struct.unpack_from("<4sII", blob, 0)
    if magic != b"glTF":
        raise ValueError(f"not a glTF binary: {glb_path}")
    chunk_len, chunk_type = struct.unpack_from("<I4s", blob, 12)
    if chunk_type != b"JSON":
        raise ValueError(f"first chunk is not JSON in {glb_path}")
    return json.loads(blob[20 : 20 + chunk_len])


TEXTURE_SLOTS = (("baseColorTexture", "pbr"), ("metallicRoughnessTexture", "pbr"), ("normalTexture", "material"), ("occlusionTexture", "material"), ("emissiveTexture", "material"))
# the shading role each glTF slot plays, in the vocabulary the materials stage binds by (the Maya network names color and bump)
SLOT_ROLES = {"baseColorTexture": "color", "metallicRoughnessTexture": "metallic_roughness", "normalTexture": "normal", "occlusionTexture": "occlusion", "emissiveTexture": "emissive", "specularTexture": "specular", "specularColorTexture": "specular_color"}
MIME_SUFFIX = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "image/ktx2": ".ktx2"}


def texture_refs(doc: dict, material: dict) -> list[dict]:
    """Every texture a material samples: slot, image name and mime type, sampler, texcoord set, and the extension it comes from."""
    images, textures = doc.get("images", []), doc.get("textures", [])
    found = []
    pbr = material.get("pbrMetallicRoughness", {})
    candidates = [(slot, (pbr if where == "pbr" else material).get(slot), "core") for slot, where in TEXTURE_SLOTS]
    for ext_name, ext in material.get("extensions", {}).items():
        candidates += [(slot, value, ext_name) for slot, value in ext.items() if slot.endswith("Texture")]
    for slot, ref, origin in candidates:
        if not isinstance(ref, dict) or "index" not in ref:
            continue
        texture = textures[ref["index"]]
        image = images[texture["source"]] if "source" in texture else {}
        # the converter writes an embedded image as <image name><suffix of its mime type> beside the stage, which is the file the materials stage reads
        file_name = Path(image["uri"]).name if image.get("uri") else f"{image.get('name', '')}{MIME_SUFFIX.get(image.get('mimeType', ''), '')}"
        found.append({"role": SLOT_ROLES.get(slot, slot), "image": file_name, "slot": slot, "extension": origin, "texture": ref["index"], "image_index": texture.get("source"), "image_name": image.get("name", ""), "mime_type": image.get("mimeType", ""), "uri": image.get("uri", ""), "sampler": texture.get("sampler"), "tex_coord": ref.get("texCoord", 0), "scale": ref.get("scale", ref.get("strength"))})
    return found


def material_records(doc: dict) -> list[dict]:
    """One record per glTF material with its PBR parameters, the textures it samples, and its primitive count."""
    primitive_counts: dict[int, int] = {}
    for mesh in doc.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            index = primitive.get("material")
            if index is not None:
                primitive_counts[index] = primitive_counts.get(index, 0) + 1
    records = []
    for index, material in enumerate(doc.get("materials", [])):
        pbr = material.get("pbrMetallicRoughness", {})
        records.append(
            {
                "shading_group": material.get("name", f"material_{index}"),
                "shader_type": "gltf_pbrMetallicRoughness",
                "usd_material_name": str(material.get("name", f"material_{index}")).replace(" ", "_").replace("-", "_"),
                "shader_parameters": {
                    "baseColorFactor": pbr.get("baseColorFactor"),
                    "metallicFactor": pbr.get("metallicFactor"),
                    "roughnessFactor": pbr.get("roughnessFactor"),
                    "emissiveFactor": material.get("emissiveFactor"),
                    "doubleSided": material.get("doubleSided"),
                },
                "extensions": sorted(material.get("extensions", {})),
                "textures": texture_refs(doc, material),
                "gltf_primitives": primitive_counts.get(index, 0),
            }
        )
    return records


def join_stage(records: list[dict], stage_path: Path) -> dict:
    """Join every material to the converted stage's meshes by bound material name."""
    from pxr import Usd, UsdShade  # noqa: PLC0415 - pxr loads only when a stage join is requested

    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise ValueError(f"stage failed to open: {stage_path}")
    bindings: dict[str, list[str]] = {}
    meshes_in_stage = 0
    # a converter that merges geometry binds materials on GeomSubset faces of one mesh, so subsets carry memberships too
    for prim in stage.Traverse():
        kind = prim.GetTypeName()
        if kind == "Mesh":
            meshes_in_stage += 1
        if kind not in ("Mesh", "GeomSubset"):
            continue
        bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if bound:
            bindings.setdefault(bound.GetPrim().GetName(), []).append(prim.GetPath().pathString)
    joined = 0
    unresolved = []
    for record in records:
        # an exact name wins; containment is the fallback for converters that suffix names, so Base_X never claims Black_Base_X
        exact = [name for name in bindings if name in (record["usd_material_name"], record["shading_group"].replace(" ", "_"))]
        matches = exact or [name for name in bindings if record["usd_material_name"] in name or record["shading_group"].replace(" ", "_") in name]
        members = sorted(path for name in matches for path in bindings[name])
        record["stage_material_names"] = matches
        record["meshes"] = members
        record["mesh_count"] = len(members)
        joined += len(members)
        if not members:
            unresolved.append(record["shading_group"])
    return {
        "stage": str(stage_path),
        "materials_recovered": len(records),
        "materials_resolved_in_stage": len(records) - len(unresolved),
        "materials_in_stage": len(bindings),
        "materials_unresolved": unresolved,
        "meshes_in_stage": meshes_in_stage,
        "meshes_joined_by_name": joined,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glb", type=Path, required=True)
    parser.add_argument("--stage", type=Path, default=None, help="the converted reference stage; joining fills the mesh memberships")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    started = time.perf_counter()
    doc = read_gltf_json(args.glb)
    records = material_records(doc)
    print(f"[NETWORK] glb={args.glb.name} materials={len(records)} meshes={len(doc.get('meshes', []))} nodes={len(doc.get('nodes', []))}", flush=True)

    payload = {
        "purpose": "material to mesh assignment derived from the glTF binary's own materials, the appearance authority for a target published without an authoring scene",
        "source": str(args.glb),
        "source_sha256": hashlib.sha256(args.glb.read_bytes()).hexdigest(),
        "derived_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generator": doc.get("asset", {}).get("generator", "unrecorded"),
        "counts": {"shading_groups": len(records), "gltf_meshes": len(doc.get("meshes", [])), "distinct_images": len(doc.get("images", []))},
        "images": [{"image": i, "name": im.get("name", ""), "mime_type": im.get("mimeType", ""), "uri": im.get("uri", ""), "embedded": "bufferView" in im} for i, im in enumerate(doc.get("images", []))],
        "records": records,
    }
    if args.stage is not None:
        payload["stage_join"] = join_stage(records, args.stage)
        join = payload["stage_join"]
        print(f"[JOIN] stage={args.stage.name} resolved={join['materials_resolved_in_stage']}/{join['materials_recovered']} meshes_joined={join['meshes_joined_by_name']}/{join['meshes_in_stage']} unresolved={','.join(join['materials_unresolved']) or 'none'}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    temporary.replace(args.out)
    print(f"[DONE] out={args.out} bytes={args.out.stat().st_size:,} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
